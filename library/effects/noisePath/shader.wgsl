// noisePath — a generator: one long tangled path of light in 3D, seen by a camera orbiting
// it with a shallow depth of field, so the strands near the focal plane are thin white-hot
// lines and the rest melt into grainy bokeh tubes. Each cycle (`cycle` beats) a new path
// draws itself in from its tip; every beat the lens punches in and splits RGB.
//
// Port of "3D Noise-Driven Path" by Kamoshika (https://compute.toys/view/3353, shader jam
// at Akiba Executable Party, Tokyo, 2026-09-27; originally Bonzomatic-Compute). The
// original is a compute scatter: about a million random points along the path per frame,
// added into an atomic buffer. Effects here are per pixel, so this gathers instead: the
// path is N_PTS points, smoothed into Catmull-Rom sub-segments, and each pixel counts the
// length of every sub-segment inside its bokeh disc (segment ∩ circle) over the disc's
// area: the original's expected hit count. `grain` rounds that count stochastically, which
// brings back its Monte-Carlo speckle.
// Changed: the original's path is cyclic noise; every pixel here has to rebuild the whole
// path, and cyclic noise at 32 points measured ~18 ms for the full canvas on the M2 (most
// of a 60 fps frame). The path is now a random walk with momentum and a pull to the centre
// (a hash per point, no trig), which keeps the look: curls, hairpins, a ball of strands.
// Left out: the original inverts the frame every other cycle (a grey flood over the whole
// wall), which isn't additive light.
// Audio: `audio` (a low-band kick adds to the beat punch: zoom + RGB split; 0 = none).
// Surface (f_param 15–17, the map trio): Mask / Reveal light by the picked map; Warp
// bends the picture round the map's shapes (the strands curve over the wall's relief);
// Focus racks the lens by the map: strands go thin and white-hot on its white and melt
// into bokeh on its dark, so the wall's features come into focus. Focus only narrows
// the bokeh (never past the `blur` dial), so it never costs more than the dial does.

const TAU: f32 = 6.2831853;
const PI: f32 = 3.1415927;
const N_PTS: i32 = 64;   // path points, rebuilt per pixel; 61 spline spans
const SUB_MAX: i32 = 6;  // most sub-segments per span (fewer on short spans)

var<private> cam_ro: vec3<f32>;
var<private> cam_side: vec3<f32>;
var<private> cam_up: vec3<f32>;
var<private> cam_dir: vec3<f32>;
var<private> cam_tan: f32;
var<private> cam_focus: f32;
var<private> cam_blur: f32;
var<private> scr_c: vec2<f32>;
var<private> scr_m: f32;

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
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

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

// One kick of the walk: uniform in [-1, 1]³.
fn kick3(k: u32, salt: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(k, salt, 40503u))) * 4.656613e-10 - vec3<f32>(1.0);
}

// A path point → (screen x px, screen y px, bokeh radius px).
fn project(w: vec3<f32>) -> vec3<f32> {
    let v = w - cam_ro;
    let z = max(dot(v, cam_dir), 0.004);
    let s = 1.0 / (z * cam_tan);
    let xy = vec2<f32>(dot(v, cam_side), -dot(v, cam_up)) * s;
    return vec3<f32>(scr_c + xy * scr_m, abs(z - cam_focus) * cam_blur * scr_m);
}

fn catmull(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, t: f32) -> vec3<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * (2.0 * p1 + (p2 - p0) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t3);
}

// Share of segment a→b inside the disc of radius r round x, over r². Exact for a
// uniform disc, so neighbouring segments add without seams or beads at the joints.
fn seg_hits(x: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let d = b - a;
    let l2 = max(dot(d, d), 1e-6);
    let ax = x - a;
    let t = dot(ax, d) / l2;
    let perp2 = max(dot(ax, ax) - t * t * l2, 0.0);
    let r2 = r * r;
    if (perp2 >= r2) { return 0.0; }
    let half = sqrt((r2 - perp2) / l2);
    let frac = clamp(t + half, 0.0, 1.0) - clamp(t - half, 0.0, 1.0);
    return frac / r2;
}

// ── The surface-map trio: f_param 15 map (catalog index), 16 mode, 17 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_FOCUS: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(15u) + 0.5), uv, blur);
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
    let curl = f_param(0u);
    let grow = f_param(1u);
    let cycle = max(f_param(2u), 1.0);
    let blur = f_param(3u);
    let focus = f_param(4u);
    let width = f_param(5u);
    let size = f_param(6u);
    let pulse = f_param(7u);
    let split = f_param(8u);
    let grain = f_param(9u);
    let exposure = f_param(10u);
    let hue = f_param(11u);
    let tint = f_param(12u);
    let audio = f_param(13u);
    let gain = f_param(14u);
    let sm_mode = u32(f_param(16u) + 0.5);
    let sm_amt = clamp(f_param(17u), 0.0, 1.0);

    let res = state.resolution.xy;
    let b = region_bbox();
    let box_px = max((b.zw - b.xy) * res, vec2<f32>(1.0));
    scr_m = 0.5 * min(box_px.x, box_px.y) * size;
    scr_c = region_centroid() * res;
    var x = uv * res;
    // The map: one read (Mask, Reveal, Focus) or three (Warp's slope), none at amount 0.
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let sl = sm_slope(uv, 0.03);
            x -= sl.xy * (0.12 * sm_amt * res.y);
        } else {
            sm_f = sm_field(uv, select(0.004, 0.012, sm_mode == M_FOCUS));
        }
    }

    // Musical clock: a new path every `cycle` beats, drawn in over the cycle.
    let beats = state.time * max(state.bpm, 1.0) / 60.0;
    let cyc = beats / cycle;
    let g = mix(1.0, fract(cyc), grow);
    let path_id = u32(max(floor(cyc), 0.0) % 65536.0);
    let salt = path_id * 7919u + u32(region_seed() * 65535.0);
    // Spans drawn so far: the path grows from its tip, the way the original's does.
    let shown = g * f32(N_PTS - 3);

    // Camera orbiting the origin at radius 0.05, looking in; focus on the origin.
    let t = state.time % (TAU * 1000.0);
    cam_ro = vec3<f32>(0.05 * sin(t), 0.0, 0.05 * cos(t));
    cam_dir = -cam_ro / 0.05;
    cam_side = normalize(vec3<f32>(-cam_dir.z, 0.0, cam_dir.x));
    cam_up = cross(cam_side, cam_dir);
    let amp_beat = pow(sin(fract(beats) * TAU) * 0.5 + 0.5, 4.0);
    let amp = min(pulse * amp_beat + audio * state.onset_low, 2.0);
    cam_tan = tan((60.0 - amp * 10.0) * PI / 360.0);
    cam_focus = 0.05 + focus;
    cam_blur = blur;
    if (sm_amt > 0.0 && sm_mode == M_FOCUS) {
        cam_blur = blur * mix(1.0, 0.06 + 0.94 * (1.0 - sm_f), sm_amt);
    }

    // RGB split: red and blue read the picture scaled out / in round the centre, fading
    // out toward the region box's edge.
    let ub = abs((uv - b.xy) / max(b.zw - b.xy, vec2<f32>(1e-4)) - vec2<f32>(0.5));
    let vig = 1.0 - smoothstep(0.41, 0.5, max(ub.x, ub.y));
    let off = (x - scr_c) * (0.18 * split * amp * vig);
    let xr = x + off;
    let xb = x - off;
    let split_on = length(off) > 0.25;

    let w2 = width * width;
    var p0 = vec3<f32>(0.0);
    var p1 = vec3<f32>(0.0);
    var p2 = vec3<f32>(0.0);
    var p3 = vec3<f32>(0.0);
    var acc = vec3<f32>(0.0);
    // The walk: velocity keeps `mom` of itself each step (loops and curls), takes a random
    // kick, and is pulled back toward the centre. `kick` holds the ball's size at about the
    // original path's (rms radius ≈ 0.02) whatever the curl.
    let mom = mix(0.3, 0.9, curl);
    let kick = 0.02 / (2.0 + 3.2 * mom * mom);
    var pos = kick3(0u, salt) * 0.012;
    var vel = vec3<f32>(0.0);
    for (var k = 0; k < N_PTS; k = k + 1) {
        vel = vel * mom + kick3(u32(k) + 1u, salt) * kick - pos * 0.15;
        pos = pos + vel;
        // Keep it off the lens: the camera orbits at 0.05, the original path stays inside ~0.04.
        pos = pos * min(1.0, 0.03 / max(length(pos), 1e-6));
        p0 = p1; p1 = p2; p2 = p3; p3 = project(pos);
        if (k < 3) { continue; }
        let span = f32(k - 3);
        if (span >= shown) { break; }
        let t_end = min(shown - span, 1.0);   // the growing tip draws part of its span
        // Skip the span unless this pixel (or its split twins) could be inside it.
        let rmax = sqrt(max(p1.z, p2.z) * max(p1.z, p2.z) + w2);
        let reach = rmax + 0.5 * distance(p1.xy, p2.xy)
                  + 0.25 * (distance(p0.xy, p1.xy) + distance(p2.xy, p3.xy)) + 2.0;
        let mid = 0.5 * (p1.xy + p2.xy);
        var near = distance(x, mid);
        if (split_on) { near = min(near, min(distance(xr, mid), distance(xb, mid))); }
        if (near > reach) { continue; }
        // Sub-segments by the span's screen length: about one per 24 px, up to SUB_MAX.
        let span_px = distance(p1.xy, p2.xy) + 0.5 * (distance(p0.xy, p1.xy) + distance(p2.xy, p3.xy));
        let n = clamp(i32(ceil(span_px * t_end / 24.0)), 1, SUB_MAX);
        let inv_n = t_end / f32(n);
        var prev = p1;
        for (var j = 1; j <= n; j = j + 1) {
            let cur = catmull(p0, p1, p2, p3, f32(j) * inv_n);
            let rm = 0.5 * (prev.z + cur.z);
            let r = sqrt(rm * rm + w2);
            var h = vec3<f32>(seg_hits(x, prev.xy, cur.xy, r));
            // Red and blue only while the beat has the split open (most of the beat it's shut).
            if (split_on) {
                h.x = seg_hits(xr, prev.xy, cur.xy, r);
                h.z = seg_hits(xb, prev.xy, cur.xy, r);
            }
            acc = acc + h * inv_n;
            prev = cur;
        }
    }

    // Expected hits per pixel. As in the original, one frame's points spread over the path
    // drawn so far, so a fresh path blazes and thins as it grows (capped at 2.5×). The level
    // is set so out-of-focus strands get a few hits a pixel and break into grain.
    let per_span = exposure * 0.008 * scr_m * scr_m / max(g, 0.4);
    let lam = acc * (per_span / PI);

    // Monte-Carlo grain: round the count stochastically, one draw per pixel per frame.
    let frame = u32(floor(state.time * 60.0) % 65536.0);
    let px = vec2<u32>(vec2<i32>(floor(x)) + vec2<i32>(4096));
    let u = f32(pcg2d(px + vec2<u32>(frame * 1973u, frame * 9277u)).x) * 2.3283064e-10;
    let hits = mix(lam, floor(lam + vec3<f32>(u)), grain);

    var col = vec3<f32>(1.0) - exp(-0.1 * max(hits, vec3<f32>(0.0)));
    col = col * oklch(1.0, 0.13 * tint, hue);
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
