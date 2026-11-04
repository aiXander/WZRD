// blueprintScan — a generator: a blueprint of nested rectangles (a kd-tree / Mondrian
// subdivision fitted to each region) drawn in thin crisp lines on black, and a scan front
// that sweeps through it and lights the outlines in a staggered cascade: a hot white
// leading edge, the band in the scan colour, an afterglow fading behind.
// Adapted from "SquareCellStructureScan" by mojovideotech (converted from glslsandbox
// e#21290.5), no licence stated. Ported and reworked for WZRD.
//
// What changed: every split line has a constant on-screen width (the recursion tracks
// each cell's size in pixels) with analytic AA and a per-level LOD fade, so nothing
// shimmers; the original's grey floor is a `base` dial at 0; lines thin and dim with depth.
// Scan modes: Diagonal (the original), Radial (from the region's centre), Depth sweep
// (near → far through the depth map), Field sweep (the trio's map orders the front, white
// first; both fall back to Diagonal without their map), Kick
// (each low-band kick launches a front; a slow idle sweep in silence), Cell flicker.
// Surface: `edge_snap` (lines lying on the wall's real edges glow brighter and keep a
// faint standing light) + the map trio (f_param 24–26: Mask, Reveal, Warp, Delay).
// Audio (`react`): kicks send a ring that lights the lines it crosses; high band sparkles
// random lines.

const MAX_LEVELS: i32 = 12;

fn pcg(x: u32) -> u32 {
    let s = x * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
fn u01(h: u32) -> f32 { return f32(h >> 8u) * (1.0 / 16777216.0); }
fn wrapf(x: f32, m: f32) -> f32 { return x - m * floor(x / m); }

fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}

// Per-pixel constants every line's light needs.
struct Ctx {
    px: f32,        // line width, pixels
    hier: f32,      // hierarchy: outer splits thicker/brighter
    halo_r: f32,    // halo radius, pixels (0 = no halo)
    pos: f32,       // the pixel's position along the scan (frame lengths)
    phase: f32,     // how far the front has travelled (frame lengths)
    period: f32,
    width: f32,
    after: f32,
    front: f32,
    stagger: f32,
    mode: u32,
    kick: f32,      // Kick: this beat's front strength
    kick_front: f32,
    idle: f32,      // Kick: the idle sweep's strength
    density: f32,   // Cell flicker: share of lines lit per slot
    sparkle: f32,   // high-band sparkle: share of lines lit per slot
    tick: f32,      // sparkle clock (slots)
};

// The scan at `behind` frame lengths behind the front: (band + afterglow, hot edge).
fn scan_env(behind: f32, c: Ctx) -> vec2<f32> {
    let lead = smoothstep(0.0, 0.006, behind);
    let core = 1.0 - smoothstep(0.0, c.width, behind);
    let tail_len = c.width * (0.5 + 4.0 * c.after);
    let tail = c.after * max(exp(-3.0 * behind / tail_len) - 0.1, 0.0) * 0.7;
    let hot = c.front * exp(-behind * 60.0);
    return vec2<f32>((core * core + tail) * lead, hot * lead);
}

// One split line's light at `dist` pixels from it, depth level `k`, stagger `s` and cell
// hash `hk`: (line coverage, scan light, hot edge, halo).
fn line_light(dist: f32, k: f32, s: f32, hk: u32, lod: f32, c: Ctx) -> vec4<f32> {
    let wk = c.px * (1.0 + c.hier * 1.5 * exp(-0.7 * k));
    let hw = max(wk, 1.0) * 0.5;
    let cov = clamp(hw + 0.5 - dist, 0.0, 1.0);
    var halo = 0.0;
    if (c.halo_r > 0.0) {
        halo = max(exp(-dist / c.halo_r) - 0.1, 0.0);
    }
    if (cov <= 0.0 && halo <= 0.0) {
        return vec4<f32>(0.0);
    }
    // Sub-pixel lines dim instead of breaking up; deep levels dim with `hier`.
    let bright = exp(-c.hier * 0.3 * k) * lod * min(wk, 1.0);
    var env = vec2<f32>(0.0);
    if (c.mode <= 3u) {
        let behind = wrapf(c.phase - c.pos - c.stagger * s * 0.6, c.period);
        env = scan_env(behind, c);
    } else if (c.mode == 4u) {
        let behind = c.kick_front - c.pos - c.stagger * s * 0.3;
        if (behind >= 0.0) {
            env = scan_env(behind, c) * c.kick;
        }
        let ib = wrapf(c.phase * 0.5 - c.pos - c.stagger * s * 0.6, c.period);
        env += scan_env(ib, c) * c.idle;
    } else {
        // Cell flicker: each line on its own clock; a slot lights it with probability density.
        let tau = c.phase * 3.0 + s * 13.0;
        let n = floor(tau);
        let fr = tau - n;
        let on = u01(pcg(hk ^ (u32(n) * 0x9e3779b9u))) < c.density;
        if (on) {
            env = vec2<f32>(exp(-fr * 2.5) * smoothstep(0.0, 0.06, fr), c.front * 0.7 * exp(-fr * 14.0));
        }
    }
    if (c.sparkle > 0.0) {
        let tau = c.tick + s * 7.0;
        let n = floor(tau);
        if (u01(pcg(hk ^ 0x51ed27u ^ (u32(n) * 0x85ebca6bu))) < c.sparkle) {
            let fr = tau - n;
            env += vec2<f32>(0.8 * exp(-fr * 4.0), 0.5 * exp(-fr * 16.0));
        }
    }
    return vec4<f32>(cov * bright, cov * bright * env.x, cov * bright * env.y, halo * bright * (env.x + env.y));
}

// ── The surface-map trio: f_param 24 map (catalog index), 25 mode, 26 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DELAY: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(24u) + 0.5), uv, blur);
}

const PAL_LINE = array<vec3<f32>, 3>(
    vec3<f32>(0.20, 0.26, 0.42),   // Blueprint: slate blue
    vec3<f32>(0.42, 0.24, 0.07),   // Amber CRT
    vec3<f32>(0.10, 0.34, 0.14),   // Matrix
);
const PAL_SCAN = array<vec3<f32>, 3>(
    vec3<f32>(0.30, 0.62, 1.00),   // cyan
    vec3<f32>(1.00, 0.52, 0.10),   // amber
    vec3<f32>(0.22, 1.00, 0.34),   // phosphor green
);

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let region = u32(f_param(0u) + 0.5) == 0u;
    let zoom = max(f_param(1u), 0.05);
    let levels = i32(clamp(f_param(2u), 1.0, 12.0) + 0.5);
    let spread = clamp(f_param(3u), 0.0, 0.98);
    let variety = f_param(4u);
    let variant = u32(max(f_param(5u), 0.0) + 0.5);
    let scroll = i_param(6u);
    let scan_mode = u32(f_param(11u) + 0.5);
    let period = max(f_param(13u), 0.5);
    let slope = f_param(16u);
    let palette = u32(f_param(20u) + 0.5);
    let snap = f_param(21u);
    let react = f_param(22u);
    let gain = f_param(23u);
    let sm_mode = u32(f_param(25u) + 0.5);
    let sm_amt = clamp(f_param(26u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;

    // The frame: Region fits each region's box (one panel each), Canvas one picture.
    let bb = region_bbox();
    var org = vec2<f32>(0.0);
    var size = vec2<f32>(1.0);
    if (region) {
        org = bb.xy;
        size = max(bb.zw - bb.xy, vec2<f32>(1e-4));
    }
    var tile = size / zoom;
    if (!region) {
        tile = vec2<f32>(1.0 / (zoom * aspect), 1.0 / zoom);
    }
    var q = (uv - org) / tile + vec2<f32>(0.0, scroll);

    // The map: Warp bends the structure along its slope (three reads), Delay and Field
    // sweep read it once; none at amount 0 outside Field sweep.
    var fld = 0.0;
    if (sm_amt > 0.0 && sm_mode == M_WARP) {
        let e = 0.02;
        let f0 = sm_field(uv, e);
        let fx = sm_field(uv + vec2<f32>(e / aspect, 0.0), e);
        let fy = sm_field(uv + vec2<f32>(0.0, e), e);
        q -= vec2<f32>(fx - f0, fy - f0) * (sm_amt * 0.3);
    }
    if (scan_mode == 3u || (sm_amt > 0.0 && sm_mode == M_DELAY)) {
        fld = sm_field(uv, 0.01);
    }

    // Where the pixel sits along the scan, in frame lengths.
    let ctr = select(vec2<f32>(0.5), region_centroid(), region);
    let rad = length((uv - ctr) * vec2<f32>(aspect, 1.0));
    let reach = 0.5 * length(size * vec2<f32>(aspect, 1.0));
    // Diagonal runs over the whole canvas in either frame: one scanner crosses the wall
    // and lights every panel it passes.
    var pos = (uv.y + slope * uv.x + max(-slope, 0.0)) / (1.0 + abs(slope));
    if (scan_mode == 1u || scan_mode == 4u) {
        pos = rad / max(reach, 1e-3);
    } else if (scan_mode == 2u && depth_bound()) {
        pos = (1.0 - surface_depth(uv, 0.004)) * 1.5;
    } else if (scan_mode == 3u && conditioning_bound(u32(f_param(24u) + 0.5))) {
        pos = 1.0 - fld;
    }

    var c: Ctx;
    c.px = f_param(7u) * res.y / 1080.0;
    c.hier = f_param(8u);
    c.halo_r = select(0.0, (2.0 + 5.0 * f_param(9u)) * res.y / 1080.0, f_param(9u) > 0.0);
    c.pos = pos;
    c.phase = i_param(12u);
    if (sm_amt > 0.0 && sm_mode == M_DELAY) {
        c.phase -= sm_amt * fld * 1.5;
    }
    c.period = period;
    c.width = max(f_param(14u), 0.01);
    c.after = f_param(17u);
    c.front = f_param(18u);
    c.stagger = f_param(15u);
    c.mode = scan_mode;
    let kick = clamp(state.onset_low, 0.0, 1.0) * react;
    // Fade the front out at the end of its beat instead of cutting it at the wrap.
    c.kick = kick * (1.0 - smoothstep(0.7, 1.0, state.beat_phase));
    c.kick_front = state.beat_phase * 1.3;
    c.idle = 0.35 * (1.0 - clamp(kick * 1.5, 0.0, 1.0));
    c.density = f_param(19u);
    c.sparkle = clamp(state.audio_high, 0.0, 1.0) * react * 0.12;
    c.tick = (state.time % 1000.0) * 6.0;

    // The tile and its seed: `variety` of the tiles get their own subdivision.
    let cell = floor(q);
    var p = q - cell;
    let ci = vec2<u32>(vec2<i32>(cell));
    let rkey = select(0u, bitcast<u32>(region_seed()), region);
    let base_seed = pcg(variant * 0x9e3779b9u ^ rkey);
    let tile_seed = pcg(base_seed ^ pcg(ci.x + pcg(ci.y)));
    var h = select(base_seed, tile_seed, u01(pcg(tile_seed ^ 0x2545f491u)) < variety);

    var ex = tile.x * res.x;   // the current cell's size along p.x / p.y, in pixels
    var ey = tile.y * res.y;
    // Level 0: the tile's own border.
    let border = min(min(p.x, 1.0 - p.x) * ex, min(p.y, 1.0 - p.y) * ey);
    var acc = line_light(border, 0.0, f32(h & 65535u) / 65536.0, h, 1.0, c);
    var halo = acc.w;
    for (var i = 0; i < MAX_LEVELS; i = i + 1) {
        if (i >= levels) { break; }
        let cp = 0.5 + (u01(h) - 0.5) * spread;
        let d = p.x - cp;
        // Fade lines whose cells shrink under a few pixels (no moiré), then stop.
        let lod = smoothstep(2.0, 8.0, min(ex * min(cp, 1.0 - cp), ey));
        if (lod <= 0.0) { break; }
        let l = line_light(abs(d) * ex, f32(i + 1), f32(h & 65535u) / 65536.0, h, lod, c);
        acc = max(acc, l);
        halo += l.w;
        let right = d > 0.0;
        var nx = p.x / cp;
        var nex = ex * cp;
        if (right) {
            nx = (p.x - cp) / (1.0 - cp);
            nex = ex * (1.0 - cp);
        }
        h = pcg(h + select(0x68e31da4u, 0xb5297a4du, right));
        p = vec2<f32>(p.y, nx);
        ex = ey;
        ey = nex;
    }

    let base = f_param(10u);
    let glow = f_param(9u);
    var line = acc.x;
    var scan = acc.y;
    let hot = acc.z;
    halo = min(halo, 2.0) * glow * 0.35;
    // A kick's ring lights the lines it crosses (Kick mode is made of them already).
    var ring = 0.0;
    if (scan_mode != 4u && kick > 0.0) {
        let fr = rad - state.beat_phase * reach * 1.2;
        ring = exp(-fr * fr / 0.0009) * kick;
        scan += line * ring * 0.9;
    }
    if (scan + hot + halo + base * line <= 0.0 && snap <= 0.0) {
        return vec4<f32>(0.0);
    }
    if (line + halo <= 0.0) {
        return vec4<f32>(0.0);
    }

    // Edge snap: split lines lying on the wall's own edges glow brighter and hold a
    // faint standing light (0 without the map: nothing changes).
    var boost = 1.0;
    var stand = 0.0;
    if (snap > 0.0 && line > 0.0) {
        let ed = smoothstep(0.1, 0.45, conditioning(MAP_EDGES_CANNY, uv, 0.002).r);
        boost = 1.0 + snap * 2.5 * ed;
        stand = snap * 0.15 * ed;
    }

    var line_col = vec3<f32>(0.0);
    var scan_col = vec3<f32>(0.0);
    if (palette >= 3u) {
        let a = c_param(0u).rgb;
        let b = c_param(1u).rgb;
        line_col = a * a;
        scan_col = b * b;
    } else {
        line_col = PAL_LINE[palette];
        scan_col = PAL_SCAN[palette];
    }
    let hot_col = mix(scan_col, vec3<f32>(1.0), 0.75);
    var col = line_col * (base * 0.8 + stand) * line
            + scan_col * (scan * 2.2 * boost + halo)
            + hot_col * hot * 2.0 * boost;
    col = vec3<f32>(1.0) - exp(-col);

    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_field(uv, 0.004), sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_field(uv, 0.004));
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
