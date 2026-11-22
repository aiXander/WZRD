// canny (shown as "Edge") — the clip's edges as light: added onto the picture up
// to half strength, over a dimmed picture (`clip`) at full strength.
// Library clip effect. Audio: drive `threshold` (or `glow`).
//
// Two passes, the memory being the first:
//   update()  one 4×4 grid of bilinear taps `blur` px apart gives everything:
//             the gradient (derivative-of-Gaussian weights, so smoothing and Sobel
//             are one kernel; Luma, or Colour = Di Zenzo, the RGB structure tensor's
//             strongest direction) and, in w, the method's scalar: a difference of
//             Gaussians (Contour, Ink) or the blurred luma (Bold).
//             Stored as (gx, gy, |g|, w), averaged over time by `decay` (0 = this
//             frame only, the default: any more smears edges that move).
//   effect()  draws the method:
//     Fine     Non-maximum suppression with a sub-pixel ridge (`ridge`),
//              anti-aliased at `width`, lit by `soft_level`: an edge's light follows
//              its contrast, so texture draws faintly and outlines brightly and
//              nothing pops at a threshold. `thin` < 1 lets the gradient band show
//              round the ridge (softer, fuller).
//     Soft     Sobel: the gradient magnitude as soft bands, `low` → `threshold`
//              a ramp (Resolume's Edge Detection look).
//     Contour  Marr–Hildreth: zero crossings of the DoG, gated by the gradient with
//              hysteresis: closed, loopy contours.
//     Ink      DoG line art: where the picture is darker (or brighter) than around it.
//     Bold     dilate − erode of the blurred luma over a `width` ring: fat outlines.
//     Canny    Fine's ridge, but each line kept or dropped whole: a weak edge (over
//              `low` × `threshold`) stays only when a walk along it, up to `link` px
//              each way, reaches a strong one. Hard machine-vision lines.
//     Flow     the default: flow-based XDoG (its own block below, and its own memory
//              layout: the structure tensor + D). Clean hard lines on the main contours.
// Strength (the engine's slider, `layer.bypass` = 1 − strength) runs in two halves
// (`strength_ramp`): 0 → 50 % adds the edges onto the untouched picture (clip +
// 2s·edges), 50 → 100 % fades the picture down from under them to `clip` (f_param
// 17), so 100 % is the edges over `clip` of the picture: 0 = edges alone on black;
// the default. `gain` 0.45 is Resolume's Edge Detection at 67 % (it mixes in gamma,
// this in linear light); its 33 % picture would be `clip` 0.09.
// f_param 15 (`fill`, once the picture's level) is retired: saved layers carry it,
// nothing reads it.
// Colour: Clip (the bright side's own colour), Tint, Direction (hue from the
// edge's orientation, Oklch), Strength (weak edges `weak`, strong `tint`), White.
// Surface (f_param 18–20, the map trio) shapes the edges, never the picture under
// them: Mask, Reveal, Trace (the map's own lines light wherever the clip is lit).

#import clip
#import time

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

const METHOD_FINE: u32 = 0u;
const METHOD_SOBEL: u32 = 1u;
const METHOD_LAPLACIAN: u32 = 2u;
const METHOD_DOG: u32 = 3u;
const METHOD_MORPH: u32 = 4u;
const METHOD_CANNY: u32 = 5u;
const METHOD_FLOW: u32 = 6u;

const C_CLIP: u32 = 0u;
const C_TINT: u32 = 1u;
const C_DIRECTION: u32 = 2u;
const C_STRENGTH: u32 = 3u;
const C_WHITE: u32 = 4u;

// ── The surface-map trio: f_param 18 map (catalog index), 19 mode, 20 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_TRACE: u32 = 2u;

fn method() -> u32 { return u32(f_param(0u) + 0.5); }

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
    if (method() == METHOD_FLOW) { return flow_update(uv, px, gxc, gyc); }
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

// ── Flow (method 6): flow-based XDoG, Kang et al. 2007 / Winnemöller et al. 2012 as
// Kyprianidis runs it on the GPU. Memory = (Exx, Exy, Eyy, D):
//   the colour structure tensor of this frame's gradient (Di Zenzo, so an edge between
//   two equally bright colours counts), half carried over from last frame so the flow's
//   direction is steady; and D, a 1-D difference of Gaussians of luma ACROSS the edge,
//   along the normal of last frame's smoothed tensor (`blur` = how far it smooths).
// effect() then averages D ALONG the edge (line integral convolution over `link` px,
// following the smoothed tangent as it curves) and thresholds it. The two 1-D passes
// make one long thin Gaussian laid along each edge: the band is σe (`blur`) wide and
// a whole `link` long, so isolated texture specks and codec noise, which have no length,
// average away and long contours stay unbroken.
const FLOW_K: f32 = 1.6;          // the DoG's surround / centre σ ratio (Marr–Hildreth)
const FLOW_SCALE: f32 = 40.0;     // D scaled so `threshold` 0.4, the default, draws a line
const FLOW_HOLD: f32 = 0.85;      // how much of last frame's D a still edge keeps
const FLOW_NOISE: f32 = 0.3;      // a change in D under this is noise (`threshold` units)
const FLOW_SKIP: f32 = 0.3;       // effect() skips the walk under this share of `threshold`
const FLOW_FLOOR: f32 = 0.004;    // sqrt(l + floor): a dark pixel's codec noise isn't magnified

fn flow_luma(uv: vec2<f32>) -> f32 {
    return sqrt(max(dot(tap(uv).rgb, LUMA), 0.0) + FLOW_FLOOR);
}

// The tensor's tangent: along the edge, perpendicular to its major eigenvector
// (f, l1 − e), the gradient's direction.
fn flow_tangent(t: vec3<f32>) -> vec2<f32> {
    let e = t.x; let f = t.y; let g = t.z;
    let l1 = 0.5 * (e + g + sqrt((e - g) * (e - g) + 4.0 * f * f));
    var grad = vec2<f32>(f, l1 - e);
    if (dot(grad, grad) < 1e-12) { grad = vec2<f32>(l1 - g, f); }
    if (dot(grad, grad) < 1e-12) { return vec2<f32>(1.0, 0.0); }
    grad = normalize(grad);
    return vec2<f32>(-grad.y, grad.x);
}

// `blur` is the detail size: the DoG's centre σe. The flow is smoothed over a wider
// σc so a line's direction comes from its surroundings, not its own pixels.
fn flow_sigma() -> f32 { return max(clamp(f_param(4u), 0.5, 8.0), 0.7); }
// The tensor smoothed over σc ≈ 2σe + 1 px: five bilinear taps (the centre and four
// diagonals σc out), each already a 2×2 average, so no mip chain is needed.
fn flow_tensor(uv: vec2<f32>) -> vec3<f32> {
    let o = (2.0 * flow_sigma() + 1.0) * 0.7071 * feedback_texel();
    return (2.0 * sample_feedback(uv).xyz
        + sample_feedback(uv + o).xyz + sample_feedback(uv - o).xyz
        + sample_feedback(uv + vec2<f32>(o.x, -o.y)).xyz
        + sample_feedback(uv + vec2<f32>(-o.x, o.y)).xyz) / 6.0;
}

// `gxc`, `gyc`: update()'s colour gradient over its 4×4 grid (a 4-tap central
// difference instead boils the line visibly more).
fn flow_update(uv: vec2<f32>, px: vec2<f32>, gxc: vec3<f32>, gyc: vec3<f32>) -> vec4<f32> {
    var ten = vec3<f32>(dot(gxc, gxc), dot(gxc, gyc), dot(gyc, gyc));
    let prev = sample_feedback(uv);
    let first = feedback_age() == 0u;
    if (!first) { ten = mix(ten, prev.xyz, 0.5); }
    // The normal to integrate across: last frame's smoothed tensor (a frame's lag only
    // steers the direction), this frame's own on the first.
    var st = ten;
    if (!first) { st = flow_tensor(uv); }
    let tg = flow_tangent(st);
    let n = vec2<f32>(tg.y, -tg.x);
    let se = flow_sigma();
    let s2 = se * FLOW_K;
    let reach = 2.0 * s2;
    // 17 taps over ±2σ of the surround: fewer, spaced wider, undersample the centre
    // Gaussian and alias codec noise into the line (measured: a third more boil).
    let step = max(reach / 8.0, 0.5);
    let steps = i32(ceil(reach / step));
    var a = 0.0; var wa = 0.0; var b = 0.0; var wb = 0.0;
    for (var i = -steps; i <= steps; i = i + 1) {
        let o = f32(i) * step;
        let l = flow_luma(uv + n * o * px);
        let ga = exp(-0.5 * o * o / (se * se));
        let gb = exp(-0.5 * o * o / (s2 * s2));
        a += l * ga; wa += ga;
        b += l * gb; wb += gb;
    }
    var d = (a / wa - b / wb) * FLOW_SCALE;
    // Against boil without trails: a small change since last frame is noise and is
    // mostly held, a large one is motion and passes at once. `decay` adds a plain
    // time average on top (trails).
    let hold = FLOW_HOLD * (1.0 - smoothstep(FLOW_NOISE, FLOW_NOISE * 4.0, abs(d - prev.w)));
    var k = max(decay_factor(f_param(9u)), hold);
    if (first) { k = 0.0; }
    d = mix(d, prev.w, k);
    return vec4<f32>(ten, d);
}

// D as the chosen polarity's line strength: Dark (the line on an edge's dark side),
// Bright, or Both.
fn flow_pol(d: f32) -> f32 {
    let pol = u32(f_param(6u) + 0.5);
    return select(select(-d, d, pol == 1u), abs(d), pol == 2u);
}

// The DoG averaged along the edge: a Gaussian over ±`link` px of the streamline,
// following the smoothed tangent as it curves. One walk reads three parallel lines,
// on the streamline (x) and `s` px to either side of it (y: −n, z: +n), so Flow's
// thinning finds its ridge on averaged D too. Each sample goes through `flow_pol`.
fn flow_lic(uv: vec2<f32>, t0: vec2<f32>, s: f32) -> vec3<f32> {
    let px = feedback_texel();
    let sm = max(clamp(f_param(3u), 0.0, 16.0) * 0.5, 0.5);
    let reach = 2.0 * sm;
    let step = max(reach / 4.0, 1.5);
    let steps = i32(ceil(reach / step));
    let n0 = vec2<f32>(t0.y, -t0.x) * s * px;
    var sum = vec3<f32>(flow_pol(sample_feedback(uv).w),
                        flow_pol(sample_feedback(uv - n0).w),
                        flow_pol(sample_feedback(uv + n0).w));
    var wsum = 1.0;
    for (var side = 0; side < 2; side = side + 1) {
        var p = uv;
        var t = t0 * (f32(side) * 2.0 - 1.0);
        for (var i = 1; i <= steps; i = i + 1) {
            p = p + t * step * px;
            let o = f32(i) * step;
            let w = exp(-0.5 * o * o / (sm * sm));
            // The normal keeps one orientation (t0's) on both sides of the walk.
            let nn = vec2<f32>(t.y, -t.x) * (f32(side) * 2.0 - 1.0) * s * px;
            sum += vec3<f32>(flow_pol(sample_feedback(p).w),
                             flow_pol(sample_feedback(p - nn).w),
                             flow_pol(sample_feedback(p + nn).w)) * w;
            wsum += w;
            // Follow the edge as it curves, by the smoothed tensor (the raw one makes the
            // walk wander and the line boil), every other step: the flow is smooth.
            if ((i & 1) == 0) {
                var nt = flow_tangent(flow_tensor(p));
                if (dot(nt, t) < 0.0) { nt = -nt; }
                t = nt;
            }
        }
    }
    return sum / wsum;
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

// Non-maximum suppression with a sub-pixel ridge: a parabola through the magnitude at
// ±s px across the edge. Returns (anti-aliased coverage of a `width` px line on the
// ridge, the magnitude at the ridge).
fn ridge(uv: vec2<f32>, n: vec2<f32>, m0: f32, width: f32) -> vec2<f32> {
    let px = feedback_texel();
    let hw = max(width * 0.5, 0.5);
    let s = clamp(width * 0.5 + 0.5, 1.0, 2.5);
    let mm = sample_feedback(uv - n * s * px).z;
    let mp = sample_feedback(uv + n * s * px).z;
    let denom = mm - 2.0 * m0 + mp;
    if (denom < -1e-5) {
        let delta = s * (mm - mp) / (2.0 * denom);
        if (abs(delta) <= s) {
            return vec2<f32>((1.0 - smoothstep(hw - 0.5, hw + 0.5, abs(delta))) * min(width, 1.0),
                             m0 - (mp - mm) * (mp - mm) / (8.0 * denom));
        }
    }
    return vec2<f32>(0.0, m0);
}

// Fine's tone curve: nothing under `lo`, then a rise that rolls off toward 1, so an
// edge's light follows its contrast and nothing pops on or off at a threshold.
fn soft_level(e: f32, lo: f32, hi: f32) -> f32 {
    return 1.0 - exp(-max(e - lo, 0.0) / hi);
}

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
        case 5u: {   // Canny: the thinned ridge, kept or dropped whole by hysteresis
            let thin = clamp(f_param(8u), 0.0, 1.0);
            let r = ridge(uv, n, m0, width);
            let shape = mix(1.0, r.x, thin);
            let e = mix(m0, r.y, thin);
            var keep = 0.0;
            if (shape > 0.0) { keep = hysteresis(uv, n, e, lo, hi); }
            out = Edge(keep * shape, e, shape);
        }
        case 6u: {   // Flow: XDoG along the edge flow. `n` is the smoothed tensor's
                     // normal here (effect() reads it), f0.w this pixel's D.
            // `thin`: toward the band's centre line only, `width` px wide (a parabola
            // through D across the edge finds it to a fraction of a pixel).
            let thin = clamp(f_param(8u), 0.0, 1.0);
            let s = clamp(flow_sigma() * 0.5, 1.0, 3.0);
            let d = flow_lic(uv, vec2<f32>(-n.y, n.x), s);
            let v = d.x;
            // Hard but anti-aliased: D varies smoothly across the σe-wide band.
            let band = smoothstep(hi * 0.6, hi, v);
            var shape = 1.0;
            if (thin > 0.0 && band > 0.0) {
                let denom = d.y - 2.0 * v + d.z;
                var cov = 0.0;
                if (denom < -1e-5) {
                    let delta = s * (d.y - d.z) / (2.0 * denom);
                    if (abs(delta) <= s) {
                        cov = (1.0 - smoothstep(hw - 0.5, hw + 0.5, abs(delta))) * min(width, 1.0);
                    }
                }
                shape = mix(1.0, cov, thin);
            }
            out = Edge(band * shape, v, shape);
        }
        default: {   // Fine: the same ridge, lit in proportion to the edge's contrast
            let thin = clamp(f_param(8u), 0.0, 1.0);
            let r = ridge(uv, n, m0, width);
            let shape = mix(1.0, r.x, thin);
            let e = mix(m0, r.y, thin);
            out = Edge(soft_level(e, lo, hi) * shape, e, shape);
        }
    }
    return out;
}

// What the slider shows at strength s = 1 − dry: picture·P + lines·L, with L = min(2s, 1)
// and P = 1 until half strength, then easing to `under` at full. The engine mixes the
// input back in linearly (out = e·(1 − dry) + picture·dry), so effect() returns the e
// that lands on it. dry < 1 here: at 1 the engine skips effect().
fn strength_ramp(lines: vec4<f32>, picture: vec4<f32>, under: f32) -> vec4<f32> {
    let dry = clamp(layer.bypass, 0.0, 1.0);
    let s = 1.0 - dry;
    let keep = mix(under, 1.0, 1.0 - smoothstep(0.5, 1.0, s));
    let lit = lines * min(2.0 * s, 1.0);
    let want = vec4<f32>(picture.rgb * keep + lit.rgb, max(picture.a * keep, lit.a));
    if (dry <= 0.0) {
        return want;
    }
    return (want - picture * dry) / max(s, 1e-4);
}

// ── Pass 2: draw ──
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) {
        return vec4<f32>(0.0);
    }
    let hi = max(f_param(1u), 1e-3);
    let lo = hi * clamp(f_param(2u), 0.05, 1.0);
    let blur = clamp(f_param(4u), 0.5, 8.0);
    let cmode = u32(f_param(10u) + 0.5);
    let hue_off = f_param(11u);
    let weight = clamp(f_param(12u), 0.0, 1.0);
    let core = clamp(f_param(13u), 0.0, 1.0);
    let glow = clamp(f_param(14u), 0.0, 1.0);
    let gain = f_param(16u);
    let under = clamp(f_param(17u), 0.0, 1.0);
    let sm_mode = u32(f_param(19u) + 0.5);
    let sm_amt = clamp(f_param(20u), 0.0, 1.0);
    let tracing = sm_amt > 0.0 && sm_mode == M_TRACE;
    // Off the clip there is nothing to outline (Morph's clamped ring would smear it).
    if (any(uv < box_lo()) || any(uv > box_hi())) {
        return vec4<f32>(0.0);
    }
    // The picture under the edges: read only when it shows (or for Trace).
    var c = vec4<f32>(0.0);
    if (layer.bypass > 0.0 || under > 0.0 || tracing) {
        c = fx_in(uv);
    }
    let picture = c * mask;
    let f0 = sample_feedback(uv);
    let m0 = f0.z;
    let mth = method();
    // Nothing to draw: no edge, no halo (it starts at half of `low`), no clip.
    let flow = mth == METHOD_FLOW;
    let scalar = mth == METHOD_DOG || mth == METHOD_MORPH || flow;
    if (!scalar && m0 < lo * 0.5 && !tracing) {
        return strength_ramp(vec4<f32>(0.0), picture, under);
    }
    let px = feedback_texel();
    var n = f0.xy / max(m0, 1e-6);
    if (flow) {
        // The smoothed tensor's normal (unsigned: a line's two sides are one direction).
        let st = flow_tensor(uv);
        // No structure anywhere near (the black most of a projected frame is): no line,
        // and none of the walk along it.
        // Nor where this pixel's own D is far under the line (`FLOW_SKIP` of it): the
        // walk's average along the edge reaches the line only at a gap's ends then.
        if ((st.x + st.z < 1e-6 || flow_pol(f0.w) < hi * FLOW_SKIP) && !tracing) {
            return strength_ramp(vec4<f32>(0.0), picture, under);
        }
        let tg = flow_tangent(st);
        n = vec2<f32>(tg.y, -tg.x);
    }

    let ed = edge_at(uv, f0, n, lo, hi);
    let e = ed.e;
    // Fine carries its own level; the others dim weak edges by `weight`.
    let lvl = select(mix(1.0, min(e / (hi * 2.5), 1.0), weight), 1.0, mth == METHOD_FINE);
    let line = ed.line * lvl;
    let halo = glow * 0.5 * smoothstep(lo * 0.5, hi * 2.0, select(m0, e, scalar)) * (1.0 - line);

    // The edge colour.
    var ink = vec3<f32>(1.0);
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
    } else if (cmode == C_STRENGTH) {
        let a = c_param(0u).rgb;
        let b = c_param(1u).rgb;
        ink = mix(b * b, a * a, smoothstep(lo, hi * 2.0, e));
    }
    var rgb = mix(ink, vec3<f32>(1.0), core * ed.shape * ed.shape) * line + ink * halo;
    var a = max(line, halo);

    // The map: one read, none at amount 0.
    var sm_k = 1.0;
    if (sm_amt > 0.0) {
        let f = conditioning_field(u32(f_param(18u) + 0.5), uv, 0.0);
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
    // `gain` and the map shape the edges only, never the picture under them.
    let lines = vec4<f32>(max(rgb, vec3<f32>(0.0)), clamp(a, 0.0, 1.0)) * (mask * gain * sm_k);
    return strength_ramp(lines, picture, under);
}
