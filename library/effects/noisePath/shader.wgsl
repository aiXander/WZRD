// noisePath — a generator: one long tangled path of light in 3D, seen by a camera orbiting
// it with a shallow depth of field, so the strands near the focal plane are thin white-hot
// lines and the rest melt into grainy bokeh tubes. Each cycle (`cycle` beats) a new path
// draws itself in from its tip; every hit of `trigger` the lens punches in and splits RGB.
//
// Port of "3D Noise-Driven Path" by Kamoshika (https://compute.toys/view/3353, shader jam
// at Akiba Executable Party, Tokyo, 2026-09-27; originally Bonzomatic-Compute). The
// original is a compute scatter: about a million random points along the path per frame,
// added into an atomic buffer. Effects here are per pixel, so this gathers instead: the
// path is N_PTS points, smoothed into Catmull-Rom sub-segments, and each pixel counts the
// length of every sub-segment inside its bokeh disc (segment ∩ circle) over the disc's
// area: the original's expected hit count. `grain` rounds that count stochastically, which
// brings back its Monte-Carlo speckle. On one region the path is walked once a frame
// (`tick`) and binned into screen tiles (`update`), so a pixel visits only the spans near
// it (~11 → ~2.8 ms at fey's dials); a layer on several regions walks it per pixel.
// Changed: the original's path is cyclic noise; when every pixel rebuilt the whole path,
// cyclic noise at 32 points measured ~18 ms for the full canvas on the M2 (most of a 60 fps
// frame). The path is now a random walk with momentum and a pull to the centre (a hash per
// point, no trig), which keeps the look: curls, hairpins, a ball of strands.
// Left out: the original inverts the frame every other cycle (a grey flood over the whole
// wall), which isn't additive light.
// Audio: `trigger` picks what fires the punch (zoom + RGB split, strength `pulse`): Kick
// (default), Snare, Hats, Bass level, or the tapped tempo (no audio needed): every beat, one
// beat of the bar (1–4), or beats 1 + 3 / 2 + 4. The tempo choices read the engine's beat
// grid (`state.beat_phase` / `bar_phase`), so they land on the tap and follow a resync.
// f_param 10 (`throb`) and 15 (`audio`) are retired: hidden, read by nothing, kept so
// saved layers load.
// Surface (f_param 17–19, the map trio): Mask / Reveal light by the picked map; Warp
// bends the picture round the map's shapes (the strands curve over the wall's relief);
// Focus racks the lens by the map: strands go thin and white-hot on its white and melt
// into bokeh on its dark, so the wall's features come into focus. Focus only narrows
// the bokeh (never past the `blur` dial), so it never costs more than the dial does.

const TAU: f32 = 6.2831853;
const PI: f32 = 3.1415927;
const N_PTS: i32 = 64;   // path points (= the 64 slots); 61 spline spans
const HIT_TAU: f32 = 0.18; // a tempo hit's decay, s (the engine's onset envelope)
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

// A path point → (screen x px, screen y px, distance off the focal plane). Its bokeh
// radius in px is that distance × cam_blur × scr_m (cam_blur varies per pixel in Focus).
fn project(w: vec3<f32>) -> vec3<f32> {
    let v = w - cam_ro;
    let z = max(dot(v, cam_dir), 0.004);
    let s = 1.0 / (z * cam_tan);
    let xy = vec2<f32>(dot(v, cam_side), -dot(v, cam_up)) * s;
    return vec3<f32>(scr_c + xy * scr_m, abs(z - cam_focus));
}

fn catmull(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, t: f32) -> vec3<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * (2.0 * p1 + (p2 - p0) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t3);
}

// Share of segment a → a + d (l2 = |d|², ≥ 1e-6) inside the disc of radius² r2 round x,
// over r2. Exact for a uniform disc, so neighbouring segments add without seams or beads
// at the joints. The segment's terms come in from the caller, shared by the three channels.
fn seg_hits(x: vec2<f32>, a: vec2<f32>, d: vec2<f32>, l2: f32, r2: f32) -> f32 {
    let ax = x - a;
    let t = dot(ax, d) / l2;
    let perp2 = max(dot(ax, ax) - t * t * l2, 0.0);
    if (perp2 >= r2) { return 0.0; }
    let half = sqrt((r2 - perp2) / l2);
    let frac = clamp(t + half, 0.0, 1.0) - clamp(t - half, 0.0, 1.0);
    return frac / r2;
}

// ── The surface-map trio: f_param 17 map (catalog index), 18 mode, 19 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_FOCUS: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(17u) + 0.5), uv, blur);
}
// The field's rise over `e` canvas heights rightward and downward (one-sided, three
// reads at blur `e`), and the field itself in z.
fn sm_slope(uv: vec2<f32>, e: f32) -> vec3<f32> {
    let f0 = sm_field(uv, e);
    let fx = sm_field(uv + vec2<f32>(e * state.resolution.y / max(state.resolution.x, 1.0), 0.0), e);
    let fy = sm_field(uv + vec2<f32>(0.0, e), e);
    return vec3<f32>(fx - f0, fy - f0, f0);
}

// This frame's path and camera, the same for every pixel (and for `tick`): sets the
// cam_* / scr_* / walk_* privates; returns (spans shown, growth g, beat amp).
var<private> walk_salt: u32;
var<private> walk_mom: f32;
var<private> walk_kick: f32;
fn frame_setup() -> vec3<f32> {
    let grow = f_param(1u);
    let cycle = max(f_param(2u), 1.0);
    let size = f_param(6u);
    let pulse = f_param(7u);

    let res = state.resolution.xy;
    let b = region_bbox();
    let box_px = max((b.zw - b.xy) * res, vec2<f32>(1.0));
    scr_m = 0.5 * min(box_px.x, box_px.y) * size;
    scr_c = region_centroid() * res;

    // Musical clock: a new path every `cycle` beats, drawn in over the cycle.
    let beats = state.time * max(state.bpm, 1.0) / 60.0;
    let cyc = beats / cycle;
    let g = mix(1.0, fract(cyc), grow);
    let path_id = u32(max(floor(cyc), 0.0) % 65536.0);
    walk_salt = path_id * 7919u + u32(region_seed() * 65535.0);

    // The punch's envelope, by `trigger`: an onset (Kick, Snare, Hats), the bass level, or
    // a hit on the tempo grid that decays like an onset: `since` = seconds after the last
    // picked beat (4 every beat; 5–8 beat 1–4 of the bar; 9 beats 1 + 3; 10 beats 2 + 4).
    let trig = u32(f_param(8u) + 0.5);
    let spb = 60.0 / max(state.bpm, 1.0);
    var env = 0.0;
    switch trig {
        case 0u: { env = state.onset_low; }
        case 1u: { env = state.onset_mid; }
        case 2u: { env = state.onset_high; }
        case 3u: { env = state.audio_low; }
        case 4u: { env = exp(-state.beat_phase * spb / HIT_TAU); }
        case 9u, 10u: { env = exp(-fract(state.bar_phase * 2.0 - 0.5 * f32(trig - 9u)) * 2.0 * spb / HIT_TAU); }
        default: { env = exp(-fract(state.bar_phase - 0.25 * f32(trig - 5u)) * 4.0 * spb / HIT_TAU); }
    }
    let amp = min(pulse * env, 2.0);
    cam_blur = f_param(3u);
    // Spans drawn so far: the path grows from its tip, the way the original's does.
    return vec3<f32>(g * f32(N_PTS - 3), g, amp);
}

// The camera and the walk's constants, for whoever walks the path (`tick`, or every
// pixel of a layer on several regions).
fn walk_setup(amp: f32) {
    // Camera orbiting the origin at radius 0.05, looking in; focus on the origin.
    let t = state.time % (TAU * 1000.0);
    cam_ro = vec3<f32>(0.05 * sin(t), 0.0, 0.05 * cos(t));
    cam_dir = -cam_ro / 0.05;
    cam_side = normalize(vec3<f32>(-cam_dir.z, 0.0, cam_dir.x));
    cam_up = cross(cam_side, cam_dir);
    cam_tan = tan((60.0 - amp * 10.0) * PI / 360.0);
    cam_focus = 0.05 + f_param(4u);

    // The walk: velocity keeps `mom` of itself each step (loops and curls), takes a random
    // kick, and is pulled back toward the centre. `kick` holds the ball's size at about the
    // original path's (rms radius ≈ 0.02) whatever the curl.
    walk_mom = mix(0.3, 0.9, f_param(0u));
    walk_kick = 0.02 / (2.0 + 3.2 * walk_mom * walk_mom);
}

// Step k of the walk.
fn walk_step(k: i32, pos: ptr<function, vec3<f32>>, vel: ptr<function, vec3<f32>>) {
    *vel = *vel * walk_mom + kick3(u32(k) + 1u, walk_salt) * walk_kick - *pos * 0.15;
    *pos = *pos + *vel;
    // Keep it off the lens: the camera orbits at 0.05, the original path stays inside ~0.04.
    *pos = *pos * min(1.0, 0.03 / max(length(*pos), 1e-6));
}

// How far from span (p0 p1 p2 p3)'s middle a pixel can still get light from it, in px.
fn span_reach(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, w2: f32) -> f32 {
    let rmax = sqrt(max(p1.z, p2.z) * max(p1.z, p2.z) + w2);
    return rmax + 0.5 * distance(p1.xy, p2.xy)
         + 0.25 * (distance(p0.xy, p1.xy) + distance(p2.xy, p3.xy)) + 2.0;
}

// Where span (p0 p1 p2 p3) can give light at all: the box round its Bézier hull (p1,
// p1 + (p2 − p0)/6, p2 − (p3 − p1)/6, p2, which holds every point of the Catmull-Rom
// curve, so every sub-segment) grown by the widest bokeh radius on it, + 1 px slack.
// Exact as a cull: outside it every seg_hits is 0. (lo.xy, hi.xy).
fn span_box(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, w2: f32) -> vec4<f32> {
    let b1 = p1 + (p2 - p0) / 6.0;
    let b2 = p2 - (p3 - p1) / 6.0;
    let zm = max(max(abs(p1.z), abs(p2.z)), max(abs(b1.z), abs(b2.z)));
    let rr = sqrt(zm * zm + w2) + 1.0;
    return vec4<f32>(min(min(p1.xy, p2.xy), min(b1.xy, b2.xy)) - vec2<f32>(rr),
                     max(max(p1.xy, p2.xy), max(b1.xy, b2.xy)) + vec2<f32>(rr));
}

fn in_box(p: vec2<f32>, bx: vec4<f32>) -> bool {
    return all(p >= bx.xy) && all(p <= bx.zw);
}

// One span's light at x (green) and its split twins xr, xb (red, blue): the Catmull-Rom
// curve p1 → p2 cut into sub-segments, each counted inside the pixel's bokeh disc. The
// growing tip draws only `t_end` of its span. Nothing unless x or a twin is within `reach`
// of the span's middle (the original cull). `tight` (the tiled path) also counts only the
// channels within reach and inside `span_box`: the others would only add zeros.
fn span_light(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, reach: f32, t_end: f32,
              x: vec2<f32>, xr: vec2<f32>, xb: vec2<f32>, split_on: bool, w2: f32, tight: bool) -> vec3<f32> {
    let mid = 0.5 * (p1.xy + p2.xy);
    var on_g = distance(x, mid) <= reach;
    var on_r = split_on && distance(xr, mid) <= reach;
    var on_b = split_on && distance(xb, mid) <= reach;
    if (!(on_g || on_r || on_b)) { return vec3<f32>(0.0); }
    if (tight) {
        let bx = span_box(p0, p1, p2, p3, w2);
        on_g = on_g && in_box(x, bx);
        on_r = on_r && in_box(xr, bx);
        on_b = on_b && in_box(xb, bx);
        if (!(on_g || on_r || on_b)) { return vec3<f32>(0.0); }
    } else {
        // The original's per-pixel walk: every channel of a span any of them is near.
        on_g = true;
        on_r = split_on;
        on_b = split_on;
    }
    // Sub-segments by the span's screen length: about one per 24 px, up to SUB_MAX.
    let span_px = distance(p1.xy, p2.xy) + 0.5 * (distance(p0.xy, p1.xy) + distance(p2.xy, p3.xy));
    let n = clamp(i32(ceil(span_px * t_end / 24.0)), 1, SUB_MAX);
    let inv_n = t_end / f32(n);
    var acc = vec3<f32>(0.0);
    var prev = p1;
    for (var j = 1; j <= n; j = j + 1) {
        let cur = catmull(p0, p1, p2, p3, f32(j) * inv_n);
        let rm = 0.5 * (prev.z + cur.z);
        let r2 = rm * rm + w2;   // the bokeh disc's radius², width included
        let d = cur.xy - prev.xy;
        let l2 = max(dot(d, d), 1e-6);
        var h = vec3<f32>(0.0);
        if (on_g) { h = vec3<f32>(seg_hits(x, prev.xy, d, l2, r2)); }
        // Red and blue apart only while the beat has the split open (most of the beat it's shut).
        if (split_on) {
            h.x = 0.0;
            h.z = 0.0;
            if (on_r) { h.x = seg_hits(xr, prev.xy, d, l2, r2); }
            if (on_b) { h.z = seg_hits(xb, prev.xy, d, l2, r2); }
        }
        acc = acc + h * inv_n;
        prev = cur;
    }
    return acc;
}

// ── One region: the walk runs once a frame, and each pixel visits only the spans near it ──
// Re-walking the path per pixel cost ~9 ms on the fey canvas (M2), and reading all 64
// slots per pixel instead cost ~7: the per-pixel loop over the path was the cost. So:
// - `tick` walks it: slot k = path point k (screen x, y px; distance off the focal plane)
//   and in w the reach of the span ending at k (k ≥ 3), at the `blur` dial, which Focus
//   only ever narrows; slot 0's w holds `slots_key`.
// - `update` bins span pairs into tiles of TILE_TEX × 4 px (memory at ¼ scale): tile (tx,
//   ty) is memory texel (tx, ty), a bit per pair (spans 2g, 2g + 1; 31 pairs) whose reach
//   disc and span_box both touch it, 8 bits a channel (exact in f16). Packed in the
//   memory's corner, not over the tile: an active texel per 2 × 2 quad kept every SIMD
//   group busy (0.85 ms → 0.45). The edge tiles run on to infinity, so a split twin or a
//   warped point off the canvas reads the nearest one.
// - `effect` ORs the masks at x and its twins and visits only the set pairs, in span
//   order, with the per-pixel cull, so it adds exactly the light the full loop did.
const TILE_TEX: i32 = 2;   // 8 px tiles (16 px: memory 0.45 → 0.28 ms, the draw a bit dearer)
const N_SPANS: i32 = 61;   // N_PTS - 3

fn tick(i: u32) -> vec4<f32> {
    let fs = frame_setup();
    walk_setup(fs.z);
    let w2 = f_param(5u) * f_param(5u);
    let bs = cam_blur * scr_m;
    var pos = kick3(0u, walk_salt) * 0.012;
    var vel = vec3<f32>(0.0);
    var q = vec4<f32>(0.0);
    var p0 = vec3<f32>(0.0);
    var p1 = vec3<f32>(0.0);
    var p2 = vec3<f32>(0.0);
    var p3 = vec3<f32>(0.0);
    for (var k = 0; k <= i32(i); k = k + 1) {
        walk_step(k, &pos, &vel);
        let pr = project(pos);
        p0 = p1; p1 = p2; p2 = p3; p3 = vec3<f32>(pr.xy, pr.z * bs);
        q = vec4<f32>(pr, 0.0);
    }
    if (i >= 3u) { q.w = span_reach(p0, p1, p2, p3, w2); }
    if (i == 0u) { q.w = slots_key(fs.z); }
    return q;
}

// Everything the slots (and the tiles) are made from, hashed to 24 bits (exact in f32):
// time, tempo, the punch, the path dials and the region. `tick` stores it in slot 0's w;
// `effect` uses the slots only while it matches its own, since a tick runs only while
// time moves and sees only the first region: a dial ridden while paused, a TAKE's first
// frame or a second region draw exactly, walking per pixel as before.
// Written out, not a loop over a local array: indexing one cost ~1 ms a frame per pixel.
fn key_mix(h: u32, v: f32) -> u32 {
    let m = (h ^ bitcast<u32>(v)) * 16777619u;
    return m ^ (m >> 15u);
}
fn key_mix4(h: u32, v: vec4<f32>) -> u32 {
    return key_mix(key_mix(key_mix(key_mix(h, v.x), v.y), v.z), v.w);
}
fn slots_key(amp: f32) -> f32 {
    var h = key_mix4(2166136261u, vec4<f32>(state.time, state.bpm, amp, region_seed()));
    h = key_mix4(h, vec4<f32>(f_param(0u), f_param(2u), f_param(3u), f_param(4u)));
    h = key_mix4(h, vec4<f32>(f_param(5u), f_param(6u), f_param(7u), f_param(8u)));
    h = key_mix4(h, region_bbox());
    h = key_mix4(h, vec4<f32>(region_centroid(), state.resolution.xy));
    return f32(h >> 8u);
}

// Tiles across and down over the memory's box (a partial tile at the far edges counts).
fn tile_count() -> vec2<i32> {
    let sz = vec2<i32>(textureDimensions(feedback_tex));
    return max((sz + vec2<i32>(TILE_TEX - 1)) / TILE_TEX, vec2<i32>(1));
}

// The pairs whose light might reach canvas px position p (clamped onto the memory).
fn tile_mask(p: vec2<f32>) -> u32 {
    let div = feedback_texel() * state.resolution.xy * f32(TILE_TEX);
    let o = layer.layer_box.xy * state.resolution.xy;
    let t = clamp(vec2<i32>(floor((p - o) / div)), vec2<i32>(0), tile_count() - vec2<i32>(1));
    let a = vec4<u32>(load_feedback(t) + vec4<f32>(0.5));
    return a.x | (a.y << 8u) | (a.z << 16u) | (a.w << 24u);
}

// A slot as a path point with its bokeh radius in px (`bs` = blur × scale).
fn slot_pt(k: i32, bs: f32) -> vec3<f32> {
    let q = slot(u32(k));
    return vec3<f32>(q.xy, q.z * bs);
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    if (region_count() > 1u) { return vec4<f32>(0.0); }
    // Tile (tx, ty) lives in texel (tx, ty): the masks pack into the memory's top-left
    // corner, so the rest of it is whole idle SIMD groups.
    let tile = vec2<i32>(floor((uv - layer.layer_box.xy) / feedback_texel()));
    let tn = tile_count();
    if (any(tile >= tn)) { return vec4<f32>(0.0); }
    let fs = frame_setup();
    // The tile's rect in canvas px, a px of slack each way; the edge tiles run on forever.
    let res = state.resolution.xy;
    let div = feedback_texel() * res * f32(TILE_TEX);
    var lo = layer.layer_box.xy * res + vec2<f32>(tile) * div - vec2<f32>(1.0);
    var hi = lo + div + vec2<f32>(2.0);
    if (tile.x == 0) { lo.x = -1e30; }
    if (tile.y == 0) { lo.y = -1e30; }
    if (tile.x == tn.x - 1) { hi.x = 1e30; }
    if (tile.y == tn.y - 1) { hi.y = 1e30; }

    let bs = cam_blur * scr_m;
    let w2 = f_param(5u) * f_param(5u);
    var p0 = slot_pt(0, bs);
    var p1 = slot_pt(1, bs);
    var p2 = slot_pt(2, bs);
    var bits = 0u;
    for (var s = 0; s < N_SPANS; s = s + 1) {
        let q3 = slot(u32(s + 3));
        let p3 = vec3<f32>(q3.xy, q3.z * bs);
        let mid = 0.5 * (p1.xy + p2.xy);
        let d = max(max(lo - mid, mid - hi), vec2<f32>(0.0));
        if (dot(d, d) <= q3.w * q3.w) {
            let bx = span_box(p0, p1, p2, p3, w2);
            if (all(bx.xy <= hi) && all(bx.zw >= lo)) { bits = bits | (1u << u32(s >> 1u)); }
        }
        p0 = p1; p1 = p2; p2 = p3;
    }
    return vec4<f32>(vec4<u32>(bits & 255u, (bits >> 8u) & 255u, (bits >> 16u) & 255u, bits >> 24u));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let blur = f_param(3u);
    let width = f_param(5u);
    let split = f_param(9u);
    let grain = f_param(11u);
    let exposure = f_param(12u);
    let hue = f_param(13u);
    let tint = f_param(14u);
    let gain = f_param(16u);
    let sm_mode = u32(f_param(18u) + 0.5);
    let sm_amt = clamp(f_param(19u), 0.0, 1.0);

    let fs = frame_setup();
    let shown = fs.x;
    let g = fs.y;
    let amp = fs.z;
    let res = state.resolution.xy;
    let b = region_bbox();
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
    if (sm_amt > 0.0 && sm_mode == M_FOCUS) {
        cam_blur = blur * mix(1.0, 0.06 + 0.94 * (1.0 - sm_f), sm_amt);
    }
    let bs = cam_blur * scr_m;

    // RGB split: red and blue read the picture scaled out / in round the centre, fading
    // out toward the region box's edge.
    let ub = abs((uv - b.xy) / max(b.zw - b.xy, vec2<f32>(1e-4)) - vec2<f32>(0.5));
    let vig = 1.0 - smoothstep(0.41, 0.5, max(ub.x, ub.y));
    let off = (x - scr_c) * (0.18 * split * amp * vig);
    let xr = x + off;
    let xb = x - off;
    let split_on = length(off) > 0.25;

    let w2 = width * width;
    var acc = vec3<f32>(0.0);
    // One region (`tiled`): the span pairs near x or its twins, in order (see `update`),
    // their points from the slots; a pair right after the last one keeps its window.
    // Several regions (or stale slots): each region has its own path (seed, centre,
    // scale), so the pixel walks it, every span. Two loops, not one with a branch inside:
    // sharing one cost the tiled path ~0.4 ms.
    let tiled = region_count() <= 1u && slot(0u).w == slots_key(amp);
    var c0 = vec3<f32>(0.0);
    var c1 = vec3<f32>(0.0);
    var c2 = vec3<f32>(0.0);
    if (tiled) {
        // All three reads unconditionally, so they overlap (with the split shut the twins
        // are x itself: the same texel).
        var bits = tile_mask(x) | tile_mask(xr) | tile_mask(xb);
        var s = -1;          // the span about to be drawn: points s … s + 3, c0–c2 its first three
        while (bits != 0u) {
            let s0 = i32(firstTrailingBit(bits)) * 2;
            bits = bits & (bits - 1u);
            if (s0 != s) { c0 = slot_pt(s0, bs); c1 = slot_pt(s0 + 1, bs); c2 = slot_pt(s0 + 2, bs); }
            s = s0;
            for (var j = 0; j < 2; j = j + 1) {
                if (s >= N_SPANS || f32(s) >= shown) { break; }
                let q3 = slot(u32(s + 3));
                let c3 = vec3<f32>(q3.xy, q3.z * bs);
                acc += span_light(c0, c1, c2, c3, q3.w, min(shown - f32(s), 1.0), x, xr, xb, split_on, w2, true);
                c0 = c1; c1 = c2; c2 = c3;
                s = s + 1;
            }
            if (s < s0 + 2) { break; }   // the path ends (or is drawn only so far) in this pair
        }
    } else {
        walk_setup(amp);
        var pos = kick3(0u, walk_salt) * 0.012;
        var vel = vec3<f32>(0.0);
        for (var k = 0; k < N_PTS; k = k + 1) {
            walk_step(k, &pos, &vel);
            let pr = project(pos);
            let c3 = vec3<f32>(pr.xy, pr.z * bs);
            if (k >= 3) {
                let span = f32(k - 3);
                if (span >= shown) { break; }
                acc += span_light(c0, c1, c2, c3, span_reach(c0, c1, c2, c3, w2), min(shown - span, 1.0),
                                  x, xr, xb, split_on, w2, false);
            }
            c0 = c1; c1 = c2; c2 = c3;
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
