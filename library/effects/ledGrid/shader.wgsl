// ledGrid — a generator: an LED matrix living on the surface. A dense grid of soft
// rounded dots on black; each cell pulses in size and brightness and drifts through
// its colours, cells under `threshold` stay exactly off.
// Adapted from "IQ ColoredGridThingy" by Inigo Quilez (shadertoy 4dBSRK, 2014), interactive
// mods by mojovideotech; licence CC BY-NC-SA 3.0. Ported and reworked for WZRD.
//
// What a cell shows comes from `source`: Twinkle (the original's hashed pulses, pcg2d instead
// of the GPU-drifting sin hash), Surface (the trio map's field at the cell centre: the wall's
// own features as an LED picture), Depth (depth at the cell centre, a slow wave travelling
// front to back; Twinkle without a depth map), Ripple (rings of cells from the region's
// centre), Audio bars (columns as a spectrum meter across low → mid → high).
// Every field is read once per pixel at the cell centre, so a cell is one flat LED.
// Audio (`react`): a kick launches a ring of lit cells from region_centroid(); high onsets
// sparkle random cells; Audio bars reads the bands.
// Surface (f_param 15–17, the map trio): Mask / Reveal per cell by the map; Warp bends the
// grid over the map's features; Tint shifts the palette by the map. In Surface source the
// trio map is the source too (one read serves both).

const TAU: f32 = 6.2831853;

const SRC_TWINKLE: u32 = 0u;
const SRC_SURFACE: u32 = 1u;
const SRC_DEPTH: u32 = 2u;
const SRC_RIPPLE: u32 = 3u;
const SRC_BARS: u32 = 4u;

const PAL_RAINBOW: u32 = 0u;
const PAL_TWO: u32 = 1u;
const PAL_MONO: u32 = 2u;
const PAL_FIRE: u32 = 3u;
const PAL_ICE: u32 = 4u;

const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_TINT: u32 = 3u;

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
// A cell (integer-valued) and a salt → two randoms in 0..1, the same on every GPU.
fn cell_hash(cell: vec2<f32>, salt: u32) -> vec2<f32> {
    let c = vec2<u32>(vec2<i32>(cell)) + vec2<u32>(salt * 7919u, salt * 104729u);
    return vec2<f32>(pcg2d(c)) * 2.3283064e-10;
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
fn picked(c: vec4<f32>) -> vec3<f32> { return c.rgb * c.rgb; }

fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(15u) + 0.5), uv, blur);
}

// The colour of a lit cell. `k` is the cell's colour key (its pulse, or the bar height),
// `e` its level above threshold, `t` the colour clock, `tint` the map's push (0 = none).
fn led_colour(pal: u32, k: f32, e: f32, t: f32, hue: f32, tint: f32, bars: bool, rnd: f32) -> vec3<f32> {
    if (pal == PAL_RAINBOW) {
        // The original: hue = time + 3.5·pulse (+ a per-cell offset, so neighbours differ).
        // Bars run green → red up the column.
        var h = hue + t + 3.5 * k + 2.4 * rnd;
        if (bars) { h = hue + 2.5 - 2.3 * k; }
        return oklch(0.70 + 0.08 * e, 0.19 - 0.03 * e, h + tint * 3.14159);
    }
    if (pal == PAL_TWO) {
        var m = 0.5 + 0.5 * cos(t + 3.5 * k + 2.4 * rnd);
        if (bars) { m = k; }
        m = fract(m + tint * 0.5);
        m = 1.0 - abs(2.0 * m - 1.0);            // stays continuous through the wrap
        return mix(picked(c_param(0u)), picked(c_param(1u)), m);
    }
    if (pal == PAL_MONO) {
        return mix(picked(c_param(0u)), picked(c_param(1u)), clamp(tint, 0.0, 1.0));
    }
    var x = clamp(select(e, k, bars) * 0.85 + 0.15 + tint * 0.6, 0.0, 1.4);
    x = min(x, 1.0);
    if (pal == PAL_FIRE) {
        return vec3<f32>(1.0, 0.16 + 0.62 * x * x, 0.02 + 0.45 * x * x * x * x);
    }
    return vec3<f32>(0.04 + 0.55 * x * x * x, 0.30 + 0.55 * x * x, 1.0);   // Ice
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let source = u32(f_param(0u) + 0.5);
    let cs = max(f_param(1u), 1e-3);              // cell, canvas heights
    let dot_size = f_param(2u);
    let roundness = f_param(3u);
    let softness = f_param(4u);
    let bloom = f_param(5u);
    let thr = f_param(6u);
    let variant = u32(f_param(8u) + 0.5);
    let pal = u32(f_param(9u) + 0.5);
    let hue = f_param(10u);
    let gain = f_param(11u);
    let canvas = f_param(12u) > 0.5;
    let depth_size = f_param(13u);
    let react = f_param(14u);
    let sm_mode = u32(f_param(16u) + 0.5);
    let sm_amt = clamp(f_param(17u), 0.0, 1.0);

    // ∫ speed dt, wrapped by the engine at 8π·64 s: every rate below is a multiple of
    // 1/4, so each phase is a whole number of turns at the wrap and never jumps.
    let t = i_param(7u) % 1608.4954;

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let sq = vec2<f32>(aspect, 1.0);
    let bb = region_bbox();
    // Region frame: the grid starts at the region box and each region gets its own pulses.
    var origin = bb.xy;
    var salt = variant + u32(region_seed() * 65535.0) * 13u;
    if (canvas) { origin = vec2<f32>(0.0); salt = variant; }
    let centre_uv = select(region_centroid(), vec2<f32>(0.5), canvas);

    // Warp (trio): the lattice slides over the map's features, one broad read at the pixel.
    var warp = vec2<f32>(0.0);
    if (sm_amt > 0.0 && sm_mode == M_WARP) {
        let wf = sm_field(uv, 0.05) - 0.5;
        let a = t * 0.125;
        warp = vec2<f32>(cos(a), sin(a)) * wf * 0.07 * sm_amt;
    }
    let q = (uv - origin) * sq + warp;            // canvas heights from the grid origin
    let p = q / cs;
    let cell = floor(p);
    let f = p - cell - 0.5;                       // -0.5..0.5 inside the cell
    let cuv = origin + ((cell + 0.5) * cs - warp) / sq;   // the cell centre, canvas uv

    let h = cell_hash(cell, salt);
    // The original's pulse, at one of four rates per cell (3/4 … 6/4).
    let rate = (3.0 + floor(h.y * 4.0)) * 0.25;
    let tw = 0.5 + 0.5 * cos(t * rate + TAU * h.x);

    // The trio's one read, at the cell centre (Mask, Reveal, Tint; Surface's source).
    var sm_f = 1.0;
    let need_field = source == SRC_SURFACE || (sm_amt > 0.0 && sm_mode != M_WARP);
    var field_ok = true;
    if (need_field) {
        field_ok = conditioning_bound(u32(f_param(15u) + 0.5));
        sm_f = sm_field(cuv, cs * 0.5);
    }
    let use_depth = depth_bound() && (source == SRC_DEPTH || depth_size > 0.0);
    var dep = 0.0;
    if (use_depth) { dep = surface_depth(cuv, cs * 0.5); }

    var b = tw;          // the cell's level 0..1 before threshold
    var k = tw;          // its colour key
    let bars = source == SRC_BARS;
    if (source == SRC_SURFACE && field_ok) {
        // The field against its own neighbourhood (a second, broad read): an even pale wall
        // sits at a dim 0.6, features brighter than their surround burn, darker ones and
        // sky go off. Works the same for thin edge maps and broad tone maps.
        let broad = sm_field(cuv, cs * 6.0);
        let rel = sm_f / max(broad, 0.08) * 0.6;
        b = clamp(rel, 0.0, 1.0) * (0.82 + 0.18 * tw);
    } else if (source == SRC_DEPTH && depth_bound()) {
        // A wave runs from the nearest surfaces back; off the surface stays dark.
        let wave = 0.5 + 0.5 * cos(TAU * 3.0 * dep + t * 0.75);
        let w2 = wave * wave;
        b = (0.2 + 0.95 * w2 * w2) * (0.55 + 0.45 * dep) * smoothstep(0.0, 0.05, dep) + 0.12 * (tw - 0.5);
        k = dep + 0.3 * wave;
    } else if (source == SRC_RIPPLE) {
        let d = length((cuv - centre_uv) * sq) / cs;  // in cells
        let ring = 0.5 + 0.5 * cos(TAU * d / 7.0 - t * 1.25);
        b = ring * ring * ring * 0.85 + 0.25 * tw;
        k = d / 14.0 + 0.3 * ring;
    } else if (bars) {
        // Columns across the frame, rows counted from its bottom edge.
        var fr = bb;
        if (canvas) { fr = vec4<f32>(0.0, 0.0, 1.0, 1.0); }
        let span = max((fr.zw - fr.xy) * sq, vec2<f32>(cs));
        let cols = max(floor(span.x / cs), 1.0);
        let rows = max(floor(span.y / cs), 1.0);
        let x = clamp((cell.x + 0.5) / cols, 0.0, 1.0);
        let y = 1.0 - ((cuv.y - fr.y) * sq.y) / span.y;   // 0 bottom … 1 top
        let lo = state.audio_low + 0.6 * state.onset_low;
        let mi = state.audio_mid + 0.5 * state.onset_mid;
        let hi = state.audio_high + 0.5 * state.onset_high;
        var spec = mix(lo, mi, smoothstep(0.0, 0.5, x));
        spec = mix(spec, hi, smoothstep(0.5, 1.0, x));
        // Each column its own wobble, so the meter reads as a spectrum not a ramp.
        let hc = cell_hash(vec2<f32>(cell.x, 7.0), salt);
        let wob = 0.75 + 0.25 * cos(t * (2.0 + floor(hc.y * 4.0)) * 0.5 + TAU * hc.x);
        let idle = 0.06 + 0.07 * (0.5 + 0.5 * cos(t * (1.0 + floor(hc.x * 3.0) * 0.25) + TAU * hc.y));
        let level = idle + clamp(spec, 0.0, 1.2) * wob * react * 0.75;
        let row_h = 1.0 / rows;
        let on = 1.0 - smoothstep(level - row_h, level, y);
        let peak = 1.0 - smoothstep(0.0, 1.5 * row_h, abs(y - level + 0.5 * row_h));
        b = thr + (1.0 - thr) * (on * 0.75 + 0.25 * peak * on);
        b = select(0.0, b, on > 0.01);
        k = clamp(y, 0.0, 1.0);
    }

    // Kick: a ring of lit cells leaving the centre; high onsets: random cells sparkle.
    var hot = 0.0;
    if (react > 0.0) {
        let d = length((cuv - centre_uv) * sq);
        let front = (d - state.beat_phase * 0.7) / max(cs * 1.2, 1e-4);
        let ring = exp(-front * front) * state.onset_low * react;
        b = max(b, mix(b, 1.0, clamp(ring, 0.0, 1.0)));
        let epoch = floor(state.time * 8.0) % 4096.0;
        let hs = cell_hash(cell + vec2<f32>(epoch * 3.0, 0.0), salt + 31u);
        let spark = step(hs.x, 0.05 * clamp(state.onset_high, 0.0, 1.0) * react);
        b = max(b, spark);
        hot = max(clamp(ring, 0.0, 1.0) * 0.5, spark);
    }

    var tint = 0.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            b *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            b *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        } else if (sm_mode == M_TINT) {
            tint = sm_f * sm_amt;
        }
    }

    // Below threshold the cell is off: exactly black.
    let e = clamp((b - thr) / max(1.0 - thr, 1e-3), 0.0, 1.0);
    if (e <= 0.0) { return vec4<f32>(0.0); }

    // The dot: a rounded square whose size follows its level (the original's pulse) and,
    // with depth, its nearness.
    var r = 0.5 * dot_size * mix(0.4, 1.0, sqrt(e));
    if (use_depth && depth_size > 0.0) {
        r *= 1.0 + depth_size * (dep - 0.5) * 0.9 * smoothstep(0.0, 0.05, dep);
    }
    r = clamp(r, 0.02, 0.49);
    let rc = roundness * r;
    let qd = abs(f) - vec2<f32>(r - rc);
    let d = length(max(qd, vec2<f32>(0.0))) + min(max(qd.x, qd.y), 0.0) - rc;   // cell units
    let aa = 1.0 / max(cs * state.resolution.y, 1.0);                              // a pixel, in cells
    let w = aa + softness * 0.3 * r;
    let cov = clamp(0.5 - d / w, 0.0, 1.0);
    // Bloom: a short floored halo in the gap, faded out before the cell's edge.
    let edge = 1.0 - smoothstep(0.36, 0.5, max(abs(f.x), abs(f.y)));
    let halo = max(exp(-max(d, 0.0) * 14.0) - 0.1, 0.0) * edge * bloom * 0.45;

    var col = led_colour(pal, k, e, t, hue, tint, bars, h.y);
    let core = exp(-dot(f, f) / max(r * r * 0.5, 1e-4));
    col = mix(col, vec3<f32>(1.0), clamp((0.08 * e * e + hot) * core, 0.0, 1.0));
    let level = e * e * 1.6 + 0.12 * e;
    col = col * level * (cov + halo);
    col = vec3<f32>(1.0) - exp(-col);
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
