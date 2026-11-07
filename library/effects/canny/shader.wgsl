// canny — edge detection of the clip: outlines on black, five algorithms.
// Library clip effect. Audio: drive `threshold` (or `glow`).
//
// Two passes, the memory being the first:
//   update()  one 4×4 grid of bilinear taps `blur` px apart gives everything:
//             the gradient (derivative-of-Gaussian weights, so smoothing and Sobel
//             are one kernel; Luma, or Colour = Di Zenzo, the RGB structure tensor's
//             strongest direction) and, in w, the method's scalar: a difference of
//             Gaussians (Laplacian, DoG) or the window's max − min (Morph).
//             Stored as (gx, gy, |g|, w), averaged over time by `decay` (0 = this
//             frame only): the de-boil for generated footage, trails when high.
//   effect()  draws the method:
//     Canny      non-maximum suppression with a sub-pixel ridge (a parabola through
//                the magnitude at ±s px across the edge), anti-aliased at `width`,
//                + hysteresis: a weak edge (over `low` × `threshold`) stays only when
//                a walk along the edge, up to `link` px each way, reaches a strong one.
//                `thin` 0 skips the thinning: the whole gradient band lights.
//     Sobel      the gradient magnitude as soft bands, `low` → `threshold` a ramp.
//     Laplacian  Marr–Hildreth: zero crossings of the DoG, gated by the gradient
//                with the same hysteresis: closed, loopy contours.
//     DoG        line art: where the picture is darker (or brighter) than around it.
//     Morph      dilate − erode of the blurred luma over a `width` ring: fat outlines.
// Strength: the engine's strength slider (`@bypass`, layer.bypass = 1 − strength)
// mixes the input back in linearly, which for thin lines on black reads as the
// picture dimming, then a jump to lines near 100 %. So this effect shapes its own
// ramp (`strength_ramp`): edges build in from the strongest (threshold eased from 3×
// down) while the picture fades as (1 − strength)².
// Colour: Clip (the bright side's own colour), Tint, Direction (hue from the
// edge's orientation, Oklch), Strength (weak edges `weak`, strong `tint`).
// Surface (f_param 17–19, the map trio): Mask, Reveal, Trace (the map's own lines
// light wherever the clip is lit, in the edge colour).

// The one place this effect reads its clip.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
// Neighbour reads clamp into the box, or its edge reads as a hard line.
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);
// Per-axis Gaussian weights of the grid's inner (±0.5) and outer (±1.5) taps.
const G_NEAR: f32 = 0.8824969;   // σ = 1 grid step: the gradient
const G_FAR: f32 = 0.3246525;
const S_NEAR: f32 = 0.7066483;   // σ = 0.6: the DoG's centre
const S_FAR: f32 = 0.0438541;
const W_NEAR: f32 = 0.9459595;   // σ = 1.5: the DoG's surround
const W_FAR: f32 = 0.6065307;
// Σ o²·G(o) over x times Σ G(o) over y, halved: a full step of height d reads ≈ d.
const GRAD_NORM: f32 = 2.2962;
// A step of height d gives a DoG peak of ≈ d / 5: scaled so thresholds mean alike.
const DOG_SCALE: f32 = 5.0;

const METHOD_CANNY: u32 = 0u;
const METHOD_SOBEL: u32 = 1u;
const METHOD_LAPLACIAN: u32 = 2u;
const METHOD_DOG: u32 = 3u;
const METHOD_MORPH: u32 = 4u;

const C_CLIP: u32 = 0u;
const C_TINT: u32 = 1u;
const C_DIRECTION: u32 = 2u;
const C_STRENGTH: u32 = 3u;

// ── The surface-map trio: f_param 17 map (catalog index), 18 mode, 19 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_TRACE: u32 = 2u;

fn method() -> u32 { return u32(f_param(0u) + 0.5); }

// K15: this frame's share of the memory that survives, from `decay` and `state.dt`.
fn decay_factor(decay: f32) -> f32 {
    let d = clamp(decay, 0.0, 1.0);
    return select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0);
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

// A colour at full strength (its largest channel 1); white where it is near black.
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    let m = max(rgb.r, max(rgb.g, rgb.b));
    return mix(vec3<f32>(1.0), rgb / max(m, 1e-3), smoothstep(0.0, 0.04, m));
}

// ── Pass 1: gradient + the method's scalar, smoothed over time ──
fn update(uv: vec2<f32>) -> vec4<f32> {
    // Off the clip there is no edge (clamped taps there repeat the box's border
    // pixels, whose gradient along the border would streak across the bars).
    if (any(uv < box_lo()) || any(uv > box_hi())) {
        return vec4<f32>(0.0);
    }
    let px = 1.0 / max(state.resolution.xy, vec2<f32>(1.0));
    let h = clamp(f_param(4u), 0.5, 8.0);
    var gxc = vec3<f32>(0.0);
    var gyc = vec3<f32>(0.0);
    var centre = 0.0;
    var surround = 0.0;
    var lmin = 1e3;
    var lmax = -1e3;
    for (var j = 0; j < 4; j = j + 1) {
        let oy = f32(j) - 1.5;
        let near_y = abs(oy) < 1.0;
        let wy = select(G_FAR, G_NEAR, near_y);
        let sy = select(S_FAR, S_NEAR, near_y);
        let ly = select(W_FAR, W_NEAR, near_y);
        for (var i = 0; i < 4; i = i + 1) {
            let ox = f32(i) - 1.5;
            let near_x = abs(ox) < 1.0;
            let wx = select(G_FAR, G_NEAR, near_x);
            // Perceptual channels (sqrt of linear), so dark edges count like bright ones.
            let s = sqrt(max(tap(uv + vec2<f32>(ox, oy) * h * px).rgb, vec3<f32>(0.0)));
            gxc += s * (ox * wx * wy);
            gyc += s * (oy * wx * wy);
            let l = dot(s, LUMA);
            centre += l * select(S_FAR, S_NEAR, near_x) * sy;
            surround += l * select(W_FAR, W_NEAR, near_x) * ly;
            lmin = min(lmin, l);
            lmax = max(lmax, l);
        }
    }
    gxc = gxc / GRAD_NORM;
    gyc = gyc / GRAD_NORM;
    let gl = vec2<f32>(dot(gxc, LUMA), dot(gyc, LUMA));
    var g = gl;
    if (u32(f_param(5u) + 0.5) == 1u) {
        // Di Zenzo: the direction the colour changes fastest, signed like the luma
        // gradient so the time average doesn't cancel itself.
        let gxx = dot(gxc, gxc);
        let gyy = dot(gyc, gyc);
        let gxy = dot(gxc, gyc);
        let lam = 0.5 * (gxx + gyy + sqrt((gxx - gyy) * (gxx - gyy) + 4.0 * gxy * gxy));
        if (lam > 1e-9) {
            let th = 0.5 * atan2(2.0 * gxy, gxx - gyy);
            var d = vec2<f32>(cos(th), sin(th));
            if (dot(d, gl) < 0.0) { d = -d; }
            g = d * sqrt(lam / 3.0);
        } else {
            g = vec2<f32>(0.0);
        }
    }
    // Normalised blurs (Σ weights = (2·(near + far))²).
    let sn = 2.0 * (S_NEAR + S_FAR);
    let wn = 2.0 * (W_NEAR + W_FAR);
    var w = (centre / (sn * sn) - surround / (wn * wn)) * DOG_SCALE;
    if (method() == METHOD_MORPH) {
        // The blurred luma itself: effect() takes its max − min over a ring.
        w = centre / (sn * sn);
    }
    var k = decay_factor(f_param(9u));
    if (feedback_age() == 0u) { k = 0.0; }
    let prev = sample_feedback(uv);
    g = mix(g, prev.xy, k);
    w = mix(w, prev.w, k);
    return vec4<f32>(g, length(g), w);
}

// Hysteresis for a weak pixel: walk along the edge up to `link` px each way; the
// strongest magnitude met (the walk stops where the edge fades under `lo`).
fn trace_best(uv: vec2<f32>, n: vec2<f32>, link: f32, lo: f32, hi: f32) -> f32 {
    let px = feedback_texel();
    let steps = min(i32(ceil(link / 1.5)), 11);
    var best = 0.0;
    for (var side = 0; side < 2; side = side + 1) {
        var p = uv;
        var t = vec2<f32>(-n.y, n.x) * (f32(side) * 2.0 - 1.0);
        for (var k = 0; k < steps; k = k + 1) {
            p = p + t * 1.5 * px;
            let q = sample_feedback(p);
            if (q.z < lo * 0.7) { break; }
            best = max(best, q.z);
            if (best >= hi) { break; }
            // Follow the edge as it curves.
            var nt = vec2<f32>(-q.y, q.x) / max(q.z, 1e-6);
            if (dot(nt, t) < 0.0) { nt = -nt; }
            t = nt;
        }
        if (best >= hi) { break; }
    }
    return best;
}

// Strong edges stay; weak ones only when linked to a strong one.
fn hysteresis(uv: vec2<f32>, n: vec2<f32>, e: f32, lo: f32, hi: f32) -> f32 {
    let strong = smoothstep(hi * 0.85, hi, e);
    let weak = smoothstep(lo * 0.85, lo, e);
    let link = clamp(f_param(3u), 0.0, 16.0);
    if (weak > strong && link >= 1.0) {
        return max(strong, weak * smoothstep(hi * 0.85, hi, trace_best(uv, n, link, lo, hi)));
    }
    return strong;
}

struct Edge {
    line: f32,    // 0..1 coverage × keep
    e: f32,       // the edge's strength, in threshold units
    shape: f32,   // the line's own profile (for `core`)
};

// The method's line at this pixel, against thresholds lo..hi.
fn edge_at(uv: vec2<f32>, f0: vec4<f32>, n: vec2<f32>, lo: f32, hi: f32) -> Edge {
    let px = feedback_texel();
    let width = clamp(f_param(7u), 0.1, 6.0);
    let hw = max(width * 0.5, 0.5);
    let m0 = f0.z;
    var out = Edge(0.0, m0, 1.0);
    switch method() {
        case 1u: {   // Sobel: soft bands
            let v = clamp((m0 - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
            out = Edge(v * v * (3.0 - 2.0 * v), m0, v);
        }
        case 2u: {   // Laplacian: zero crossings of the DoG along the gradient
            let w0 = f0.w;
            let wp = sample_feedback(uv + n * px).w;
            let wm = sample_feedback(uv - n * px).w;
            var d = 9.0;
            if (w0 * wp < 0.0) { d = min(d, w0 / (w0 - wp)); }
            if (w0 * wm < 0.0) { d = min(d, w0 / (w0 - wm)); }
            if (w0 == 0.0) { d = 0.0; }
            let cov = (1.0 - smoothstep(hw - 0.5, hw + 0.5, d)) * min(width, 1.0);
            var keep = 0.0;
            if (cov > 0.0) { keep = hysteresis(uv, n, m0, lo, hi); }
            out = Edge(cov * keep, m0, cov);
        }
        case 3u: {   // DoG line art
            let pol = u32(f_param(6u) + 0.5);
            var v = -f0.w;                      // Dark: darker than around it
            if (pol == 1u) { v = f0.w; }        // Bright
            if (pol == 2u) { v = abs(f0.w); }   // Both
            let r = clamp((v - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
            out = Edge(r * r * (3.0 - 2.0 * r), v, r);
        }
        case 4u: {   // Morph: dilate − erode of the blurred luma over a ring `width` px
            // wide, so outlines come out fat with hard sides and texture stays blurred away.
            let rad = max(width, 1.0) * px;
            var lmax = f0.w;
            var lmin = f0.w;
            for (var i = 0; i < 8; i = i + 1) {
                let an = f32(i) * 0.7853982;
                // Inside the clip's box: past it the memory is 0, a false outline.
                let q = clamp(uv + vec2<f32>(cos(an), sin(an)) * rad, box_lo() + px * 0.5, box_hi() - px * 0.5);
                let v = sample_feedback(q).w;
                lmax = max(lmax, v);
                lmin = min(lmin, v);
            }
            let r = lmax - lmin;
            let v = smoothstep(hi * 0.85, hi, r) * mix(0.5, 1.0, smoothstep(hi, hi * 2.5, r));
            out = Edge(v, r, 1.0);
        }
        default: {   // Canny
            let thin = clamp(f_param(8u), 0.0, 1.0);
            let s = clamp(width * 0.5 + 0.5, 1.0, 2.5);
            let mm = sample_feedback(uv - n * s * px).z;
            let mp = sample_feedback(uv + n * s * px).z;
            let denom = mm - 2.0 * m0 + mp;
            var cov = 0.0;
            var peak = m0;
            if (denom < -1e-5) {
                let delta = s * (mm - mp) / (2.0 * denom);
                if (abs(delta) <= s) {
                    cov = (1.0 - smoothstep(hw - 0.5, hw + 0.5, abs(delta))) * min(width, 1.0);
                    peak = m0 - (mp - mm) * (mp - mm) / (8.0 * denom);
                }
            }
            let shape = mix(1.0, cov, thin);
            let e = mix(m0, peak, thin);
            var keep = 0.0;
            if (shape > 0.0) { keep = hysteresis(uv, n, e, lo, hi); }
            out = Edge(keep * shape, e, shape);
        }
    }
    return out;
}

// What the slider shows at strength s, as what effect() must return so that the
// engine's mix(e, input, 1 − s) lands on it: lines + input·(1 − s)².
fn strength_ramp(lines: vec4<f32>, input: vec4<f32>) -> vec4<f32> {
    let dry = clamp(layer.bypass, 0.0, 1.0);
    if (dry <= 0.0) {
        return lines;
    }
    // mix(e, in, dry) = e·(1 − dry) + in·dry = lines + in·dry²
    //   ⇒ e = lines / (1 − dry) − in·dry. dry < 1 here (at 1 the engine skips effect()).
    return lines / max(1.0 - dry, 1e-4) - input * dry;
}

// ── Pass 2: draw ──
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) {
        return vec4<f32>(0.0);
    }
    // The strength slider: edges build in from the strongest (threshold 3× → 1×
    // over the first half) and brighten over the first third.
    let strength = 1.0 - clamp(layer.bypass, 0.0, 1.0);
    let ease = smoothstep(0.0, 0.5, strength);
    let hi = max(f_param(1u), 1e-3) * mix(3.0, 1.0, ease);
    let lo = hi * clamp(f_param(2u), 0.05, 1.0);
    let blur = clamp(f_param(4u), 0.5, 8.0);
    let cmode = u32(f_param(10u) + 0.5);
    let hue_off = f_param(11u);
    let weight = clamp(f_param(12u), 0.0, 1.0);
    let core = clamp(f_param(13u), 0.0, 1.0);
    let glow = clamp(f_param(14u), 0.0, 1.0);
    let fill = clamp(f_param(15u), 0.0, 1.0);
    let gain = f_param(16u);
    let sm_mode = u32(f_param(18u) + 0.5);
    let sm_amt = clamp(f_param(19u), 0.0, 1.0);
    let tracing = sm_amt > 0.0 && sm_mode == M_TRACE;
    let dry = layer.bypass > 0.0;

    // The input as the engine mixes it back in (only read while it does).
    var input = vec4<f32>(0.0);
    if (dry) {
        input = fx_in(uv) * mask;
    }
    // Off the clip there is nothing to outline (Morph's clamped ring would smear it).
    if (any(uv < box_lo()) || any(uv > box_hi())) {
        return strength_ramp(vec4<f32>(0.0), input);
    }
    let f0 = sample_feedback(uv);
    let m0 = f0.z;
    let mth = method();
    // Nothing to draw: no edge, no halo (it starts at half of `low`), no clip.
    let scalar = mth == METHOD_DOG || mth == METHOD_MORPH;
    if (!scalar && m0 < lo * 0.5 && fill <= 0.0 && !tracing) {
        return strength_ramp(vec4<f32>(0.0), input);
    }
    let px = feedback_texel();
    let n = f0.xy / max(m0, 1e-6);

    let ed = edge_at(uv, f0, n, lo, hi);
    let e = ed.e;
    let lvl = mix(1.0, min(e / (hi * 2.5), 1.0), weight);
    let line = ed.line * lvl * smoothstep(0.0, 0.33, strength);
    let halo = glow * 0.5 * smoothstep(lo * 0.5, hi * 2.0, select(m0, e, scalar)) * (1.0 - line);

    // The edge colour.
    var ink = vec3<f32>(1.0);
    var c = vec4<f32>(0.0);
    if (fill > 0.0 || tracing) {
        c = fx_in(uv);
    }
    if (cmode == C_CLIP) {
        // The bright side's colour: the gradient points toward it.
        ink = hue_of(tap(uv + n * (blur + 1.0) * px).rgb);
    } else if (cmode == C_TINT) {
        let t = c_param(0u).rgb;
        ink = t * t;
    } else if (cmode == C_DIRECTION) {
        // Orientation, not polarity: a line keeps its colour along its length.
        let ang = 2.0 * atan2(n.y, n.x) + hue_off * 6.2831853;
        ink = hue_of(oklch(0.78, 0.17, ang));
    } else {
        let a = c_param(0u).rgb;
        let b = c_param(1u).rgb;
        ink = mix(b * b, a * a, smoothstep(lo, hi * 2.0, e));
    }
    var rgb = mix(ink, vec3<f32>(1.0), core * ed.shape * ed.shape) * line + ink * halo;
    rgb += c.rgb * fill;
    var a = max(max(line, halo), c.a * fill);

    // The map: one read, none at amount 0.
    var sm_k = 1.0;
    if (sm_amt > 0.0) {
        let f = conditioning_field(u32(f_param(17u) + 0.5), uv, 0.0);
        if (sm_mode == M_TRACE) {
            let lit = smoothstep(0.06, 0.3, sqrt(max(dot(c.rgb, LUMA), 0.0)));
            let wall_e = f * lit * sm_amt;
            let wall_ink = select(ink, hue_of(c.rgb), cmode == C_CLIP || cmode == C_DIRECTION);
            rgb = max(rgb, wall_ink * wall_e);
            a = max(a, wall_e);
        } else if (sm_mode == M_REVEAL) {
            sm_k = smoothstep(sm_amt - 0.1, sm_amt, f);
        } else {
            sm_k = mix(1.0, f, sm_amt);
        }
    }
    let lines = vec4<f32>(max(rgb, vec3<f32>(0.0)), clamp(a, 0.0, 1.0)) * (mask * gain * sm_k);
    return strength_ramp(lines, input);
}
