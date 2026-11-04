// lavaFlow — a generator: flowing marbled filaments on black, lava-lamp contours.
// An iterated cosine domain warp (each step pushes x by a cosine of y and y by a
// cosine of x, at rising frequency and falling amplitude) folds a plane into
// marbled filaments; its contour lines glow on black.
// Adapted from "Lavalamp" (ISF, "Transformed by assistant", no original author or
// licence stated), the well-known iterative cosine domain-warp pattern. Ported and
// reworked for WZRD.
// Changes: a black floor (the original's 1/|sin| glow lit every pixel, ≥ 10 % grey),
// constant-width anti-aliased lines from the warp's own Jacobian (tracked through the
// loop, so no derivatives and an early mask-out), a loop that stops at `iterations`
// (the last one fades in, so the dial is continuous), styles, palettes, a region frame.
// Wall: `grain` steers the warp along the wall's grain (surface_flow) and lights the
// filaments that run with it; `relief` bends the contours along equal-depth lines
// (surface_depth), like a topographic map. Without flow / depth both do nothing.
// Audio (scaled by `react`): low band swells the warp, a kick brightens a ring of
// contours leaving the region's centre, high band thins the lines.
// Surface trio (f_param 15–17): Mask / Reveal / Warp (the domain pushed along the map's
// slope) / Delay (the map offsets the flow's phase, so motion travels across it).

const TAU: f32 = 6.2831853;
const PI: f32 = 3.1415927;
const MAX_ITER: i32 = 12;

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
fn bmod(x: f32, n: f32) -> f32 { return x - n * floor(x / n); }
fn hash11(x: f32) -> f32 {
    var v = u32(i32(x) + 1000000) * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return f32((v >> 22u) ^ v) * 2.3283064e-10;
}

// Molten ramp: black → deep red → orange → white, linear light.
fn heat(x: f32) -> vec3<f32> {
    let r = clamp(x * 2.2, 0.0, 1.0);
    let g = clamp(x * 1.7 - 0.4, 0.0, 1.0);
    let b = clamp(x * 1.6 - 1.05, 0.0, 1.0);
    return vec3<f32>(r * sqrt(r), g * g * 0.8, b * b * 0.7);
}

// A line of half-width `w` (in |sin φ| units) at e = |sin φ| = 0: a gaussian core
// plus a short glow whose tail is floored to exact black.
fn line_core(e: f32, w: f32) -> f32 {
    let q = e / max(w, 1e-4);
    return exp(-q * q);
}
fn line_glow(e: f32, w: f32) -> f32 {
    return max(exp(-e / max(3.0 * w, 1e-4)) - 0.25, 0.0) * (1.0 / 0.75);
}

// ── The surface-map trio: f_param 15 map (catalog index), 16 mode, 17 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DELAY: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(15u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let style = u32(f_param(0u) + 0.5);
    let iters = clamp(f_param(1u), 1.0, f32(MAX_ITER));
    let react = clamp(f_param(14u), 0.0, 1.0);
    let amp = f_param(2u);
    let boil = 0.5 * react * state.audio_low;          // the low band swells the big folds
    let fx = f_param(3u);
    let fy = f_param(4u);
    let scale = max(f_param(5u), 0.05);
    let canvas = f_param(7u) > 0.5;
    let lw = f_param(8u) / (1.0 + 0.8 * react * state.audio_high);
    let lc = f_param(9u);
    let palette = u32(f_param(10u) + 0.5);
    let gain = f_param(11u);
    let grain = clamp(f_param(12u), 0.0, 1.0);
    let relief = clamp(f_param(13u), 0.0, 1.0);
    let sm_mode = u32(f_param(16u) + 0.5);
    let sm_amt = clamp(f_param(17u), 0.0, 1.0);

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    // Frame: the region's own (centre, height, per-region desync) or one canvas picture.
    let bb = region_bbox();
    var centre = region_centroid();
    var fh = sqrt(clamp(bb.w - bb.y, 0.04, 1.0));   // forms grow with the region, sub-linearly
    var seed = region_seed();
    if (canvas) { centre = vec2<f32>(0.5); fh = 1.0; seed = 0.0; }
    var a = (uv - centre) * vec2<f32>(aspect, 1.0);

    // ∫ speed dt, wrapped at 20π: every phase below is 2π-periodic in it.
    var t = i_param(6u) + seed * TAU;
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let e = 0.03;
            let f0 = sm_field(uv, e);
            let gx = sm_field(uv + vec2<f32>(e / aspect, 0.0), e) - f0;
            let gy = sm_field(uv + vec2<f32>(0.0, e), e) - f0;
            a -= vec2<f32>(gx, gy) * (0.25 * sm_amt);
        } else {
            sm_f = sm_field(uv, 0.006);
            if (sm_mode == M_DELAY) { t -= sm_f * sm_amt * 5.0; }
        }
    }

    // The plane: 2 units across the frame's height (the original's short side), y up.
    let k = 2.0 / (scale * fh);
    let p0 = vec2<f32>(a.x, -a.y) * k + vec2<f32>(seed * 5.3, seed * 3.1);
    let px = k / max(state.resolution.y, 1.0);      // one projector pixel, in plane units

    // Wall: the grain's line direction (sign-free: used only as the projector d·dᵀ), its
    // line strength, and the relief. Depth and grain live in one surface texel, so the two
    // reads at one blur compile to one sample.
    var gc = 0.0;
    var gedge = 0.0;
    var wall_phase = 0.0;
    var d = vec2<f32>(1.0, 0.0);
    if (grain > 0.0 || relief > 0.0) {
        let fl = surface_flow(uv, 0.04);
        let dv = vec2<f32>(fl.x * aspect, -fl.y);
        d = dv / max(length(dv), 1e-4);
        gc = grain * fl.z;
        gedge = grain * fl.w;
        // Grain: the phase climbs with the wall's (blurred) line strength, so contours run
        // parallel to its mortar lines and carvings, like iso-lines round them. Relief:
        // equal-depth lines, a topographic map (0 without a depth map).
        wall_phase = gedge * 6.0 + relief * 10.0 * surface_depth(uv, 0.04);
    }
    // Steering: a share of each warp step is turned onto the grain's axis.
    let gs = 0.6 * gc;
    let m00 = 1.0 + gs * (d.x * d.x - 1.0);
    let m01 = gs * d.x * d.y;
    let m11 = 1.0 + gs * (d.y * d.y - 1.0);

    // The warp, with its Jacobian J (rows jx = ∇p.x, jy = ∇p.y w.r.t. p0).
    var p = p0;
    var jx = vec2<f32>(1.0, 0.0);
    var jy = vec2<f32>(0.0, 1.0);
    for (var j = 1; j <= MAX_ITER; j = j + 1) {
        let fi = f32(j);
        if (fi - 1.0 >= iters) { break; }
        let wt = clamp(iters - (fi - 1.0), 0.0, 1.0);   // the last step fades in
        let ai = wt * amp * (1.0 + boil / (fi * fi)) / fi;
        let ax = fi * fx * p.y + t;
        let dx = ai * cos(ax);
        let djx = jy * (-ai * fi * fx * sin(ax));
        let ay = fi * fy * (p.x + dx) + t;
        let dy = ai * cos(ay);
        let djy = (jx + djx) * (-ai * fi * fy * sin(ay));
        p += vec2<f32>(m00 * dx + m01 * dy, m01 * dx + m11 * dy);
        jx += m00 * djx + m01 * djy;
        jy += m01 * djx + m11 * djy;
    }

    // Contour phase: the original's sin(t − x − y), `line_count` times as dense.
    let phi = lc * (p.x + p.y) - t + wall_phase;
    let grad = (jx + jy) * lc;                        // ∇φ in plane units
    let glen = length(grad);
    let fw = glen * px;                               // phase change per pixel
    let s = sin(phi);
    let e = abs(s);
    let ew = abs(cos(phi)) * fw;                      // |sin φ| change per pixel
    let band = bmod(round(phi / PI), 20.0);          // nearest line's index (t's wrap shifts it by 20)
    let warp_d = length(p - p0);
    let comp = glen / max(lc * 1.4142, 1e-4);         // how squeezed the filament is

    // Lines: a physical width that never drops under a pixel; fade where lines get denser
    // than a pixel can hold (moiré).
    var v = 0.0;
    let dense = 1.0 - smoothstep(0.9, 2.8, fw);
    if (style == 1u) {
        // Liquid: soft filled bands round each line, dark gaps between.
        // Bands sit on every other line (cos φ > 0 side), so dark gaps separate them.
        let wl = clamp(0.7 * lw, 0.1, 1.6);
        let c = cos(phi);
        let b = smoothstep(1.0 - wl, 1.0 - 0.05 * wl, c + ew);
        let body = b * (0.45 + 0.55 * smoothstep(0.0, 1.0, (c - (1.0 - wl)) / wl));
        v = (body * 0.9 + 0.5 * line_core(e, 0.06 * lw + ew) * b) * (0.75 + 0.5 * hash11(bmod(round(phi / TAU), 10.0) + 5.0));
    } else if (style == 2u) {
        // Marble: fine veins, a second finer family threading between, brightness
        // varying per vein.
        let em = abs(sin(phi * 2.0));
        let ewm = ew * 2.0;
        let w1 = max(0.03 * lw, ewm * 1.1);
        let vary = 0.4 + 0.6 * hash11(bmod(round(phi * 2.0 / PI), 40.0));
        let phi2 = phi * 4.3 + 1.3 * (p.x - p.y);
        let e2 = abs(sin(phi2));
        let w2 = max(0.03 * lw, ew * 4.6);
        v = (line_core(em, w1) * 1.3 + line_glow(em, w1 * 0.7) * 0.3) * vary
          + line_core(e2, w2) * 0.7 * smoothstep(0.2, 1.0, cos(phi * 0.7 + 1.3));
    } else {
        // Contours: thin luminous lines with a short floored glow (the original's look).
        let w = max(0.06 * lw, ew * 1.1);
        let ec = 0.06 * lw / w;                       // energy kept when AA widens a line
        v = line_core(e, w) * ec + line_glow(e, w) * 0.4;
    }
    v *= dense;

    // Grain: filaments running with the wall's lines glow a little hotter.
    if (gc > 0.0) {
        let gd = dot(d, grad / max(glen, 1e-5));
        v *= 1.0 + 0.6 * gc * (1.0 - gd * gd - 0.5);
    }

    // A kick: a ring of brighter contours leaves the region's centre.
    let rr = length((uv - centre) * vec2<f32>(aspect, 1.0)) / fh;
    let front = rr - state.beat_phase * 1.1;
    let ring = exp(-front * front * 40.0) * state.onset_low * react;
    v *= 1.0 + 1.6 * ring;

    // Colour from the structure: hot where squeezed, hue from band index and warp depth.
    let hot = clamp(v * 0.6 + 0.25 * clamp(comp - 1.0, 0.0, 2.0), 0.0, 1.0);
    var col = vec3<f32>(0.0);
    if (palette == 0u) {
        let c0 = c_param(0u).rgb;
        col = mix(c0 * c0, vec3<f32>(1.0), hot * hot * 0.6) * v;
    } else if (palette == 1u) {
        let x = v * (0.6 + 0.35 * hash11(band + 17.0) + 0.3 * clamp(comp - 1.0, 0.0, 1.5));
        col = heat(x) * 1.6;
    } else if (palette == 2u) {
        col = oklch(0.66 + 0.24 * hot, 0.13 * (1.0 - 0.6 * hot), 3.55 + 0.55 * sin(warp_d * 1.7 + band * 0.6283)) * v;
    } else if (palette == 3u) {
        let h = 2.45 + 2.7 * smoothstep(0.2, 1.4, warp_d + 0.25 * sin(band * 1.885));
        col = oklch(0.72 + 0.2 * hot, 0.16 * (1.0 - 0.5 * hot), h) * v;
    } else if (palette == 4u) {
        col = oklch(0.72 + 0.18 * hot, 0.19 * (1.0 - 0.5 * hot), band * 0.9425 + warp_d * 1.2) * v;
    } else {
        let c0 = c_param(0u).rgb;
        let c1 = c_param(1u).rgb;
        let m = 0.5 + 0.5 * sin(band * 1.2566 + warp_d * 2.2);
        col = mix(mix(c0 * c0, c1 * c1, m), vec3<f32>(1.0), hot * hot * 0.4) * v;
    }

    col = vec3<f32>(1.0) - exp(-col * 1.4 * gain);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
