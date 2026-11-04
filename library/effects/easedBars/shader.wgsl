// easedBars — a generator: bars of light on black, each holding one bright crest that
// slides along it with one of 30 easing curves, the bars staggered in phase so a wave of
// light ripples across them (mirrored about the frame's centre by default).
// Adapted from "Gradient Bars" by Joshua Batty (shadertoy M3fyRs); easing functions from
// shadertoy 7tf3Ws (easings.net formulas). No licence stated. Ported and reworked for WZRD.
//
// What changed from the original: the grey wash became thin crests on true black
// (`crest_width`, `black_point`, `glow`), the bars can be laid out as columns, rows,
// rings, spokes, depth slices or bands of a wall map, colour palettes, beat sync,
// relief shading from the wall's normals, audio, and the surface-map trio.
// Audio (scaled by `react`): a kick sends a brighter crest pulse out across the bars from
// the centre; the low band widens the crests.
// Surface (f_param 24–26, the map trio): Mask / Reveal light by the picked map; Warp bends
// the bars along the map's slope; Delay offsets each pixel's phase by the map, so the
// wave runs over the wall's features.

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;

// Layouts (f_param 0).
const L_COLUMNS: u32 = 0u;
const L_ROWS: u32 = 1u;
const L_RINGS: u32 = 2u;
const L_SPOKES: u32 = 3u;
const L_DEPTH: u32 = 4u;
const L_FIELD: u32 = 5u;

// ── Easings (x in 0..1; Back and Elastic overshoot) ──────────────────────────
fn ease_out_bounce(x0: f32) -> f32 {
    let n1 = 7.5625;
    let d1 = 2.75;
    if (x0 < 1.0 / d1) {
        return n1 * x0 * x0;
    } else if (x0 < 2.0 / d1) {
        let x = x0 - 1.5 / d1;
        return n1 * x * x + 0.75;
    } else if (x0 < 2.5 / d1) {
        let x = x0 - 2.25 / d1;
        return n1 * x * x + 0.9375;
    }
    let x = x0 - 2.625 / d1;
    return n1 * x * x + 0.984375;
}

fn ease(x: f32, id: u32) -> f32 {
    let u = 2.0 - 2.0 * x;          // the InOut second half's (-2x + 2)
    let lo = x < 0.5;
    let c1 = 1.70158;
    let c2 = c1 * 1.525;
    let c3 = c1 + 1.0;
    let c4 = TAU / 3.0;
    let c5 = TAU / 4.5;
    switch (id) {
        case 0u: { return 1.0 - cos(x * PI * 0.5); }
        case 1u: { return sin(x * PI * 0.5); }
        case 2u: { return 0.5 - 0.5 * cos(PI * x); }
        case 3u: { return x * x; }
        case 4u: { return 1.0 - (1.0 - x) * (1.0 - x); }
        case 5u: { return select(1.0 - u * u * 0.5, 2.0 * x * x, lo); }
        case 6u: { return x * x * x; }
        case 7u: { let v = 1.0 - x; return 1.0 - v * v * v; }
        case 8u: { return select(1.0 - u * u * u * 0.5, 4.0 * x * x * x, lo); }
        case 9u: { let x2 = x * x; return x2 * x2; }
        case 10u: { let v = (1.0 - x) * (1.0 - x); return 1.0 - v * v; }
        case 11u: { let x2 = x * x; let u2 = u * u; return select(1.0 - u2 * u2 * 0.5, 8.0 * x2 * x2, lo); }
        case 12u: { let x2 = x * x; return x2 * x2 * x; }
        case 13u: { let v = 1.0 - x; let v2 = v * v; return 1.0 - v2 * v2 * v; }
        case 14u: { let x2 = x * x; let u2 = u * u; return select(1.0 - u2 * u2 * u * 0.5, 16.0 * x2 * x2 * x, lo); }
        case 15u: { return select(exp2(10.0 * x - 10.0), 0.0, x <= 0.0); }
        case 16u: { return select(1.0 - exp2(-10.0 * x), 1.0, x >= 1.0); }
        case 17u: {
            if (x <= 0.0) { return 0.0; }
            if (x >= 1.0) { return 1.0; }
            return select((2.0 - exp2(-20.0 * x + 10.0)) * 0.5, exp2(20.0 * x - 10.0) * 0.5, lo);
        }
        case 18u: { return 1.0 - sqrt(max(1.0 - x * x, 0.0)); }
        case 19u: { let v = x - 1.0; return sqrt(max(1.0 - v * v, 0.0)); }
        case 20u: {
            let a = 2.0 * x;
            return select((sqrt(max(1.0 - u * u, 0.0)) + 1.0) * 0.5, (1.0 - sqrt(max(1.0 - a * a, 0.0))) * 0.5, lo);
        }
        case 21u: { return c3 * x * x * x - c1 * x * x; }
        case 22u: { let v = x - 1.0; return 1.0 + c3 * v * v * v + c1 * v * v; }
        case 23u: {
            let a = 2.0 * x;
            let b = 2.0 * x - 2.0;
            return select((b * b * ((c2 + 1.0) * b + c2) + 2.0) * 0.5, (a * a * ((c2 + 1.0) * a - c2)) * 0.5, lo);
        }
        case 24u: {
            if (x <= 0.0) { return 0.0; }
            if (x >= 1.0) { return 1.0; }
            return -exp2(10.0 * x - 10.0) * sin((x * 10.0 - 10.75) * c4);
        }
        case 25u: {
            if (x <= 0.0) { return 0.0; }
            if (x >= 1.0) { return 1.0; }
            return exp2(-10.0 * x) * sin((x * 10.0 - 0.75) * c4) + 1.0;
        }
        case 26u: {
            if (x <= 0.0) { return 0.0; }
            if (x >= 1.0) { return 1.0; }
            let s = sin((20.0 * x - 11.125) * c5);
            return select(exp2(-20.0 * x + 10.0) * s * 0.5 + 1.0, -exp2(20.0 * x - 10.0) * s * 0.5, lo);
        }
        case 27u: { return 1.0 - ease_out_bounce(1.0 - x); }
        case 28u: { return ease_out_bounce(x); }
        case 29u: {
            return select((1.0 + ease_out_bounce(2.0 * x - 1.0)) * 0.5, (1.0 - ease_out_bounce(1.0 - 2.0 * x)) * 0.5, lo);
        }
        default: { return x; }
    }
}

// ── Helpers (cookbook) ───────────────────────────────────────────────────────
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

// ── The surface-map trio: f_param 24 map (catalog index), 25 mode, 26 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DELAY: u32 = 3u;
const SM_BLUR: f32 = 0.008;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(24u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    var lay = u32(f_param(0u) + 0.5);
    let columns = max(f_param(1u), 1.0);
    let mirror = f_param(2u) > 0.5;
    let gap = f_param(3u);
    let canvas = f_param(4u) > 0.5;
    let easing = u32(f_param(5u) + 0.5);
    let beat_sync = f_param(7u) > 0.5;
    let beat_div = exp2(round(f_param(8u)) - 2.0);          // 1/4, 1/2, 1, 2, 4 bars
    let stagger = f_param(9u);
    let phase_iter = round(max(f_param(10u), 1.0));
    let odd_flip = f_param(12u);
    let gradient_pow = max(f_param(13u), 0.01);
    let balance = f_param(14u);
    let react = f_param(23u);
    let crest_width = max(f_param(15u), 0.01) * (1.0 + 0.6 * react * clamp(state.audio_low, 0.0, 1.5));
    let black_point = min(f_param(16u), 0.95);
    let glow = f_param(17u);
    let relief = f_param(18u);
    let gain = f_param(19u);
    let palette = u32(f_param(20u) + 0.5);
    let hue = f_param(21u) * TAU;
    let hue_spread = f_param(22u);
    let sm_mode = u32(f_param(25u) + 0.5);
    let sm_amt = clamp(f_param(26u), 0.0, 1.0);

    let res = state.resolution.xy;
    let aspect = res.x / max(res.y, 1.0);

    // The map: one read (Mask, Reveal, Delay, Field bands) or three (Warp's slope); none
    // unless a mode is up or the layout reads it.
    var p_uv = uv;
    var field = 0.0;
    let warp = sm_amt > 0.0 && sm_mode == M_WARP;
    if (warp) {
        let e = 0.03;
        let f0 = sm_field(uv, e);
        let fx = sm_field(uv + vec2<f32>(e / max(aspect, 1e-3), 0.0), e);
        let fy = sm_field(uv + vec2<f32>(0.0, e), e);
        field = f0;
        p_uv = uv - vec2<f32>((fx - f0) / max(aspect, 1e-3), fy - f0) * (0.25 * sm_amt);
    } else if (lay == L_FIELD || sm_amt > 0.0) {
        field = sm_field(uv, SM_BLUR);
    }

    // The frame: the region's box (default) or the whole canvas.
    var lo = region_bbox().xy;
    var hi = region_bbox().zw;
    var centre = region_centroid();
    if (canvas) {
        lo = vec2<f32>(0.0);
        hi = vec2<f32>(1.0);
        centre = vec2<f32>(0.5);
    }
    let size = max(hi - lo, vec2<f32>(1e-4));
    let local = (p_uv - lo) / size;                          // 0..1 across the frame, y down
    let size_px = size * res;

    if (lay == L_DEPTH && !depth_bound()) {
        lay = L_ROWS;                                     // no depth map: rows
    }

    // Each layout gives q (stripe coordinate: its floor is the stripe), n_idx (stripes
    // from the centre outward, so stripe / n_idx runs 0..1), the coordinate along the
    // bar (0..1) and px_q, one projector pixel in stripe units (for the gutter's edge).
    var q = 0.0;
    var n_idx = columns;
    var along = 0.0;
    var px_q = columns / max(size_px.x, 1.0);
    var fold = mirror;
    switch (lay) {
        case 1u: {                                           // rows
            let s = local.y;
            q = select(s * columns, abs(s - 0.5) * columns, mirror);
            along = local.x;
            px_q = columns / max(size_px.y, 1.0);
        }
        case 2u: {                                           // rings round the centre
            let rel = (p_uv - centre) * vec2<f32>(aspect, 1.0);
            let half_diag = 0.5 * length(size * vec2<f32>(aspect, 1.0));
            let r = length(rel) / max(half_diag, 1e-4);
            q = r * columns * 0.5;
            n_idx = columns * 0.5;
            let a = atan2(rel.x, -rel.y) / TAU + 0.5;            // 0..1 round, 0 at the bottom
            along = 1.0 - abs(a - 0.5) * 2.0;                     // mirrored: seamless
            px_q = columns * 0.5 / max(half_diag * res.y, 1.0);
            fold = false;
        }
        case 3u: {                                           // spokes from the centre
            let rel = (p_uv - centre) * vec2<f32>(aspect, 1.0);
            let half_diag = 0.5 * length(size * vec2<f32>(aspect, 1.0));
            let rl = length(rel);
            let a = atan2(rel.x, -rel.y) / TAU + 0.5;            // 0 at the bottom, 0.5 at the top
            q = select(a * columns, abs(a - 0.5) * columns, mirror);
            along = clamp(rl / max(half_diag, 1e-4), 0.0, 1.0);
            px_q = columns / max(TAU * rl * res.y, 1.0);
        }
        case 4u: {                                           // depth slices, nearest first
            let d = surface_depth(p_uv, 0.006);
            // One slice per column step over the whole depth range (a wall spans ~a tenth of it).
            q = (1.0 - d) * columns;
            along = fract(q);
            px_q = 0.06;
            n_idx = columns;
            fold = false;
        }
        case 5u: {                                           // bands of the picked map
            q = field * columns * 0.5;
            along = fract(q);
            px_q = 0.06;
            n_idx = columns * 0.5;
            fold = false;
        }
        default: {                                           // columns
            let s = local.x;
            q = select(s * columns, abs(s - 0.5) * columns, mirror);
            along = 1.0 - local.y;                               // the original runs bottom-up
        }
    }
    if (fold) {
        n_idx = columns * 0.5;
    }
    let stripe = floor(q);
    let stripe_n = stripe / max(n_idx, 1.0);

    // The phase: integrated speed (∫ speed dt, wrap 1) or locked to musical time.
    var base = i_param(6u);
    if (beat_sync) {
        base = fract(state.time * state.bpm / 240.0 / beat_div);
    }
    var phase_off = stripe_n * stagger;
    if (!canvas) {
        // A group cascades: each region picks up the wave where the previous left it.
        phase_off += stagger * f32(region_index()) / max(f32(region_count()), 1.0);
    }
    if (sm_amt > 0.0 && sm_mode == M_DELAY) {
        phase_off += field * sm_amt;
    }
    let phase = fract(base + phase_off);
    let lfo = ease(phase, easing) * phase_iter - phase_iter * 0.5;

    // The gradient along each bar, flipped on even stripes by `odd_flip`, crossfading with
    // its inverse over time (`invert_speed`, turns per second).
    let even = (stripe - 2.0 * floor(stripe * 0.5)) < 0.5;
    var sec = clamp(along, 0.0, 1.0);
    sec = mix(sec, select(sec, 1.0 - sec, even), odd_flip);
    var g = pow(max(sec, 0.0), gradient_pow);
    let inv = 0.5 - 0.5 * cos(TAU * i_param(11u));        // 0 while invert_speed is 0
    g = mix(g, 1.0 - g, inv);
    // The crossfade squeezes the gradient's range to |1 - 2 inv|; measuring the crest in
    // bar lengths instead of cycles keeps it the same width, so mid-crossfade the crest
    // races off the bar's end and returns reversed, where the original washed the whole
    // bar grey (a full-bar flash on black).
    let squeeze = max(abs(1.0 - 2.0 * inv), 1e-3);

    // The crest: where the original's 1 - balance(0.5 + 0.5 sin(2π(lfo + g))) peaks (at a
    // cycle position of 0.75). d is the distance to it in bar lengths; outside `crest_width`
    // it is exactly black.
    let x = fract(lfo + g);
    let d = abs(fract(x - 0.25) - 0.5) / squeeze;            // 0 at the crest, in bar lengths
    let dn = min(d * (0.5 / crest_width), 0.5);
    let sv = sin(PI * dn);
    let v = sv * sv;                                         // the original's 0.5+0.5 sin, 0 at the crest
    let gamma = exp(mix(-2.0, 2.0, balance));
    let w = 1.0 - pow(max(v, 0.0), gamma);
    var e = max(w - black_point, 0.0) / (1.0 - black_point);
    // A soft halo round the crest, exactly 0 at 1.8 crest widths.
    let hk = max(1.0 - d / (crest_width * 1.8), 0.0);
    e += hk * hk * 0.22 * glow;

    // The gutter between bars: a thin black line on each stripe edge.
    if (gap > 0.0) {
        let fq = fract(q);
        let edge = min(fq, 1.0 - fq);
        let aa = clamp(px_q, 1e-3, 0.25);
        e *= smoothstep(gap * 0.5, gap * 0.5 + aa, edge);
    }
    if (e <= 0.0) { return vec4<f32>(0.0); }

    // A kick: a brighter crest pulse sweeps out across the bars from the centre over a beat.
    let front = state.beat_phase * 1.3 - 0.15;
    let kd = (stripe_n - front) * 3.5;
    let kick = react * clamp(state.onset_low, 0.0, 1.0) * exp(-kd * kd);
    e *= 1.0 + 1.6 * kick;

    // Relief: the crest brightens on faces sloping toward a raking light from the upper left
    // and dims on faces sloping away, so the bars read as sliding over the wall's form. The
    // slope is exaggerated ×3: a facade's mouldings turn only a few degrees (`fey`). No
    // depth map: the normal is (0, 0, 1) and the shade 1.
    if (relief > 0.0) {
        let n = surface_normal(uv, 0.004);
        let slope = dot(n.xy, vec2<f32>(-0.64, 0.77)) / max(n.z, 0.25);
        let shade = clamp(1.0 + 3.0 * slope, 0.1, 2.0);
        e *= mix(1.0, shade, relief);
    }

    // Colour.
    var tint = vec3<f32>(1.0);
    let ca = c_param(0u).rgb;
    let cb = c_param(1u).rgb;
    switch (palette) {
        case 1u: { tint = mix(ca * ca, cb * cb, clamp(stripe_n, 0.0, 1.0)); }
        case 2u: { tint = oklch(0.78, 0.14, hue + stripe_n * hue_spread * TAU); }
        case 3u: { tint = oklch(0.78, 0.14, hue + phase * hue_spread * TAU); }
        default: { tint = ca * ca; }
    }
    let hot = min(e, 1.0);
    var col = tint * e * 1.25 + vec3<f32>(0.22) * hot * hot * hot;
    col = vec3<f32>(1.0) - exp(-col);

    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, field, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, field);
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
