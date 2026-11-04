// rippleLattice — a generator: concentric ripples pulse out of each region's centre and
// warp a lattice of thin neon points and lines into rings, with a chromatic fringe (one
// ripple phase per colour channel) and a hot core.
// Adapted from "Creation by Silexars" by Danilo Guanabara / Silexars (shadertoy XsXXDn;
// ISF import by Old Salt), licence not stated. Ported and reworked for WZRD.
//
// Fixes vs the original: `mod` on negatives → fract; the centre singularity (c / l and
// p / l) clamped; the lattice square on any output (`aspect_fix`); the glow's 1/d tail
// floored so black stays black between lines; alpha = TIME dropped; a pixel-footprint
// cap so compressed cells fade instead of sparkling.
// Surface: `relief` delays the ring phase by surface_depth (near parts ring first); the
// trio (f_param 18–20) masks, reveals, warps the lattice along a map's slope, or delays
// the rings by the map.
// Audio (`react`): a kick launches an extra ring from the centre, audio_mid spreads the
// chroma fringe, audio_high makes the lattice cells shimmer.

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

// One ripple source at `p` (frame heights from it, square units): the radial push
// `amp · breath · |sin(f·l − 2(z + ph))|` (the original's, its breath (sin z + 1) lifted
// to 0.5..2 so the rings never collapse to a bare lattice), faded to 0 at the very
// centre so the direction never goes singular. xy = the push, z = |d push / d l| (how
// hard it stretches the lattice there, for the footprint cap).
fn ripple(p: vec2<f32>, f: f32, z: f32, ph: f32, amp: f32) -> vec3<f32> {
    let l = length(p);
    let dir = p / max(l, 1e-4);
    let breath = (0.5 + 0.75 * (sin(z) + 1.0)) * amp * smoothstep(0.0, 0.06, l);
    let s = f * l - 2.0 * (z + ph);
    return vec3<f32>(dir * (breath * abs(sin(s))), breath * f * abs(cos(s)));
}

// ── The surface-map trio: f_param 18 map (catalog index), 19 mode, 20 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DELAY: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(18u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let ring_freq = f_param(1u);
    let amp = f_param(2u);
    let grid = f_param(3u);
    let line_w = f_param(4u);
    let chroma = f_param(5u);
    let shape = u32(f_param(6u) + 0.5);
    let cmode = u32(f_param(7u) + 0.5);
    let hue = f_param(8u);
    let aspect_fix = f_param(9u) > 0.5;
    let twin = f_param(10u) > 0.5;
    let spread = f_param(11u);
    let off = vec2<f32>(f_param(12u), f_param(13u));
    let canvas = f_param(14u) > 0.5;
    let relief = f_param(15u);
    let react = f_param(16u);
    let gain = f_param(17u);
    let sm_mode = u32(f_param(19u) + 0.5);
    let sm_amt = clamp(f_param(20u), 0.0, 1.0);

    // The frame: the region's centroid and bbox height (Region), or one picture across
    // the canvas (Canvas). Units are frame heights, square.
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let b = region_bbox();
    let h = select(max(b.w - b.y, 0.02), 1.0, canvas);
    let fw = select(max(b.z - b.x, 0.02), 1.0, canvas);
    let centre = select(region_centroid(), vec2<f32>(0.5), canvas);
    let q = (uv - centre) * vec2<f32>(aspect, 1.0) / h - off;
    // aspect_fix off: the lattice stretches with the frame, as the original did on screen.
    let lat_x = select(h / (fw * aspect), 1.0, aspect_fix);

    // ∫ speed dt (descriptor `integrate`): riding `speed` bends the rings, never jumps.
    // Everything z feeds is 2π-periodic, so the wrap is seamless.
    let seed = select(region_seed(), 0.0, canvas);
    let z0 = i_param(0u) % (TAU * 32.0) + seed * TAU;

    // Per-pixel ring delay: relief (depth: near parts ring first) and the trio's Delay.
    var ph = 0.0;
    if (relief > 0.0 && depth_bound()) {
        ph += relief * surface_depth(uv, 0.02) * 4.0;
    }
    var push = vec2<f32>(0.0);
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            // The field's slope (three reads at a blur): the lattice slides down it, so its
            // points gather along the wall's features.
            let e = 0.02;
            let f0 = sm_field(uv, e);
            let fx = sm_field(uv + vec2<f32>(e / aspect, 0.0), e);
            let fy = sm_field(uv + vec2<f32>(0.0, e), e);
            push = vec2<f32>(fx - f0, fy - f0) * (sm_amt * 4.0);
        } else {
            sm_f = sm_field(uv, select(0.004, 0.012, sm_mode == M_DELAY));
            if (sm_mode == M_DELAY) { ph += sm_f * sm_amt * 4.0; }
        }
    }

    // A kick: a ring leaves the centre each beat and shoves the lattice as it passes.
    let lc = length(q);
    let front = lc - state.beat_phase * 0.9;
    let kick = exp(-front * front * 60.0) * state.onset_low * react;
    let kick_push = q / max(lc, 1e-4) * (kick * 0.12);
    let chroma_k = 0.07 * chroma * (1.0 + 2.0 * state.audio_mid * react);
    let shimmer = state.audio_high * react * 0.6;
    let t_sh = i_param(0u) % (TAU * 32.0) * 6.0;

    let src = vec2<f32>(spread, 0.0);
    let px_frame = 1.0 / (max(state.resolution.y, 1.0) * h); // one pixel, in frame heights
    var e3 = vec3<f32>(0.0);
    for (var i = 0; i < 3; i = i + 1) {
        let z = z0 + f32(i + 1) * chroma_k;
        var r = vec3<f32>(0.0);
        if (twin) {
            r = ripple(q - src, ring_freq, z, ph, amp) + ripple(q + src, ring_freq, z, ph, amp);
        } else {
            r = ripple(q, ring_freq, z, ph, amp);
        }
        let gq = q + r.xy + kick_push - push;
        let g = vec2<f32>(gq.x * lat_x, gq.y) * grid + vec2<f32>(0.5);
        // How many lattice cells one pixel spans (radial stretch only, analytic: no
        // derivatives, so the mask early-out above stays legal).
        let fp = px_frame * grid * (1.0 + r.z);
        let a = abs(fract(g) - vec2<f32>(0.5));
        let cell = floor(g);
        var w = 0.012 * line_w;
        if (shimmer > 0.0) {
            w *= 1.0 + shimmer * sin(TAU * hash22(cell + vec2<f32>(4096.0)).x + t_sh);
        }
        let dmin = 0.6 * fp;
        let e_pt = w / max(length(a), dmin);
        // Lines run along the cell borders, half a cell off the points: no line is pinned
        // to the axes through the centre (the radial push never moves those), and Both
        // reads as a grid with a point in every cell.
        let al = vec2<f32>(0.5) - a;
        let e_ln = w / max(min(al.x, al.y), dmin);
        var e = e_pt * 1.5;
        if (shape == 1u) { e = e_ln * 0.7; }
        else if (shape == 2u) { e = max(e_pt, e_ln * 0.45); }
        // The 1/d tail floored to true black; cells finer than ~2 px fade out.
        e = max(e - 0.22, 0.0) * (1.0 - smoothstep(0.2, 0.5, fp));
        e3[i] = e;
    }

    // Hot centre, clamped: the original's c / l with l bounded away from 0.
    var lm = lc;
    if (twin) { lm = min(length(q - src), length(q + src)); }
    let fall = 0.3 / max(lm, 0.07);
    let v = e3 * (sqrt(fall) * 0.55 + fall * 0.45) * (1.0 + kick * 2.5);

    var col = v;
    if (cmode == 1u) {
        let c1 = c_param(0u).rgb; let c2 = c_param(1u).rgb; let c3 = c_param(2u).rgb;
        col = c1 * c1 * v.x + c2 * c2 * v.y + c3 * c3 * v.z;
    } else if (cmode == 2u) {
        let m = (v.x + v.y + v.z) / 3.0;
        col = oklch(0.78, 0.13, hue) * m * 1.5 + vec3<f32>(max(m - 1.2, 0.0) * 0.4);
    } else if (cmode == 3u) {
        let hh = hue + lc * 2.5 - z0 * 0.15;
        col = (oklch(0.74, 0.15, hh) * v.x + oklch(0.74, 0.15, hh + 2.094) * v.y
             + oklch(0.74, 0.15, hh + 4.189) * v.z) * 1.5;
    }
    col = vec3<f32>(1.0) - exp(-col * 1.2);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
