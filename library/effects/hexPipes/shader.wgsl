// hexPipes — a generator: a honeycomb of interlocking hex Truchet pipes glowing on
// black, with arrowhead packets and dashed rails of light flowing along the paths
// while a ring swirl bends the drifting plane.
// Adapted from "HexTruchWarpFlow2" by mojovideotech (ISF), based on shadertoy ltVBDw by
// dr2, licence Creative Commons Attribution-NonCommercial-ShareAlike 3.0. Ported and
// reworked for WZRD.
//
// Dials (f_param): 0 scale (hex radius, canvas heights), 1 thickness, 2 flow (∫),
// 3 drift (∫), 4 warp, 5 swirl_rings, 6 arrows, 7 dashes, 8 style, 9 tube_glow,
// 10 tube_shade, 11 bg, 12 palette, 13 hue, 14 variant, 15 frame, 16 gain, 17 react,
// 18 depth_scale, 19 edge_glow, 20–22 the surface-map trio. Colours: 0 tube, 1 packet, 2 bg.
// Wall hooks: depth_scale (hexes grow on nearer relief, surface_depth), edge_glow (pipes
// flare where they cross the wall's canny edges). Audio (× react): a kick pulse runs out
// through the pipes from the region centre, the mid band speeds the packets (slot 0 holds
// its integral, fn tick), the high band sparkles packets.

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;
const SQRT3: f32 = 1.7320508;
const HSQRT3: f32 = 0.8660254;
// The cell hash repeats every 64 cells on both lattice axes, so the drift (along
// lattice vector (64, 64), length 3·64 = 192 hex units, at 30°) wraps without a pop.
const HPERIOD: f32 = 64.0;
const DRIFT_DIR: vec2<f32> = vec2<f32>(0.8660254, 0.5);

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash_cell(cid: vec2<f32>, salt: u32) -> vec2<f32> {
    let m = cid - HPERIOD * floor(cid / HPERIOD);
    let v = vec2<u32>(vec2<i32>(m + vec2<f32>(0.5))) + vec2<u32>(salt * 131u, salt * 977u + 7u);
    return vec2<f32>(pcg2d(v)) * 2.3283064e-10;
}
fn hash_u(a: u32, b: u32) -> f32 {
    return f32(pcg2d(vec2<u32>(a, b)).x) * 2.3283064e-10;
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

// Pointy-top hex of circumradius 1: pixel → axial cell (cube rounding), and back.
fn pix_to_hex(p: vec2<f32>) -> vec2<f32> {
    let cx = p.x / SQRT3 - p.y / 3.0;
    let cz = p.y * (2.0 / 3.0);
    let c = vec3<f32>(cx, -cx - cz, cz);
    var r = floor(c + vec3<f32>(0.5));
    let dr = abs(r - c);
    r -= step(dr.yzx, dr) * step(dr.zxy, dr) * dot(r, vec3<f32>(1.0));
    return r.xz;
}
fn hex_to_pix(h: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(SQRT3 * (h.x + 0.5 * h.y), 1.5 * h.y);
}
fn hex_edge_dist(p0: vec2<f32>) -> f32 {
    let p = abs(p0);
    return HSQRT3 - p.x + 0.5 * min(p.x - SQRT3 * p.y, 0.0);
}
fn rot2(q: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a); let s = sin(a);
    return vec2<f32>(q.x * c - q.y * s, q.x * s + q.y * c);
}
// 0 inside a shape whose signed distance is d (hex units), 1 px of soft edge.
fn fill(d: f32, px: f32) -> f32 {
    return clamp(0.5 - d / px, 0.0, 1.0);
}

// Slot 0.x: ∫ flow · react · audio_mid · 1.5 dt, in packets (wrapped to 0..1).
fn tick(i: u32) -> vec4<f32> {
    if (i != 0u || slots_age() == 0u) {
        return vec4<f32>(0.0);
    }
    let b = slot(0u).x + f_param(2u) * clamp(f_param(17u), 0.0, 1.0) * state.audio_mid * 1.5 * state.dt;
    return vec4<f32>(b - floor(b), 0.0, 0.0, 0.0);
}

// ── The surface-map trio: f_param 20 map, 21 mode, 22 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DRIVE: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(20u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let scale = max(f_param(0u), 0.005);
    let hw = clamp(f_param(1u), 0.02, 0.4);
    let warp = f_param(4u);
    let rings = f_param(5u);
    let arrows = f_param(6u);
    let dashes = f_param(7u);
    let style = u32(f_param(8u) + 0.5);
    let tube_glow = f_param(9u);
    let tube_shade = clamp(f_param(10u), 0.0, 1.0);
    let bg = f_param(11u);
    let palette = u32(f_param(12u) + 0.5);
    let hue0 = f_param(13u);
    let variant = u32(max(f_param(14u), 0.0) + 0.5);
    let canvas_frame = f_param(15u) > 0.5;
    let gain = f_param(16u);
    let react = clamp(f_param(17u), 0.0, 1.0);
    let depth_scale = clamp(f_param(18u), 0.0, 1.0);
    let edge_glow = clamp(f_param(19u), 0.0, 1.0);
    let sm_mode = u32(f_param(21u) + 0.5);
    let sm_amt = clamp(f_param(22u), 0.0, 1.0);

    // Frame: region-local (centre, swirl radius from its box, own pattern) or one canvas.
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var centre = region_centroid();
    var radius = max(0.5 * (region_bbox().w - region_bbox().y), 0.05);
    var salt = u32(region_seed() * 65536.0) + variant * 7919u;
    if (canvas_frame) {
        centre = vec2<f32>(0.5);
        radius = 0.5;
        salt = variant * 7919u;
    }
    let local = (uv - centre) * vec2<f32>(aspect, 1.0);   // canvas heights

    // Depth hook: nearer relief carries bigger hexes (a smooth, blurred zoom field).
    var unit = scale;
    if (depth_scale > 0.0 && depth_bound()) {
        let d = surface_depth(uv, 0.15);
        unit *= exp2(depth_scale * (d - 0.5));
    }
    var p = local / unit;

    // Ring swirl: a displacement whose direction turns with distance from the centre.
    let rn = length(local) / radius;
    let sw_ang = rn * rings * PI + (state.time * 0.15) % (TAU * 100.0);
    p += vec2<f32>(-sin(sw_ang), cos(sw_ang)) * warp * 0.45;
    // Drift: the plane slides along a lattice diagonal (wraps exactly at 192 hex units).
    p += DRIFT_DIR * i_param(3u);

    // Surface map: Warp pushes the pipes along the field's slope (3 reads); Drive reads 1.
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let e = 0.03;
            let f0 = sm_field(uv, e);
            let fx = sm_field(uv + vec2<f32>(e / aspect, 0.0), e);
            let fy = sm_field(uv + vec2<f32>(0.0, e), e);
            p -= vec2<f32>(fx - f0, fy - f0) * (sm_amt * 3.5);
        } else {
            sm_f = sm_field(uv, select(0.006, 0.025, sm_mode == M_DRIVE));
        }
    }

    // One projector pixel in hex units, for anti-aliasing.
    let px = 1.0 / max(state.resolution.y * unit, 1.0);

    // Truchet: each hex keeps three alternating vertices (picked by its random dir) and
    // draws a radius-0.5 arc round each; the nearest arc is this pixel's pipe.
    let cid = pix_to_hex(p);
    let pc = hex_to_pix(cid);
    let hc = hash_cell(cid, salt);
    let dir = select(-1.0, 1.0, hc.x < 0.5);
    var v = pc + vec2<f32>(0.0, -dir);
    var vid = 0u;
    var dd = dot(v - p, v - p);
    let v1 = pc + vec2<f32>(HSQRT3, 0.5 * dir);
    let d1 = dot(v1 - p, v1 - p);
    if (d1 < dd) { v = v1; dd = d1; vid = 1u; }
    let v2 = pc + vec2<f32>(-HSQRT3, 0.5 * dir);
    let d2 = dot(v2 - p, v2 - p);
    if (d2 < dd) { v = v2; dd = d2; vid = 2u; }
    let r = sqrt(dd);
    let sr = r - 0.5;                 // signed distance across the pipe (hex units)
    let wz = abs(sr);

    // Colours.
    var tube_col = c_param(0u).rgb * c_param(0u).rgb;
    var pk_col = c_param(1u).rgb * c_param(1u).rgb;
    let bg_col = c_param(2u).rgb * c_param(2u).rgb;
    if (palette == 1u) {
        // Hue follows the arc's own centre: neighbouring arcs of a path stay close.
        let hp = v * 0.32;
        let hue = hue0 + 1.1 * sin(hp.x + 0.6 * sin(hp.y * 1.3)) + 0.7 * cos(hp.y * 0.9 - 0.4 * hp.x) + 0.35 * (hc.y - 0.5);
        tube_col = oklch(0.62, 0.17, hue);
        pk_col = oklch(0.86, 0.16, hue + 2.6);
    }

    var col = vec3<f32>(0.0);
    let halo_w = 0.12;
    // Background tiles (off at bg 0): bright rims and a faint fill, hidden under the pipes.
    if (bg > 0.0) {
        let de = hex_edge_dist(p - pc);
        let rim = exp(-(de * de) / max(4.0 * px * px, 1e-6));
        let tile = 0.25 + 0.35 * smoothstep(0.15, 0.8, de);
        let under = smoothstep(hw - px, hw + 0.04 + px, wz);
        col += bg_col * bg * (tile + rim) * under;
    }

    if (wz < hw + halo_w + 2.0 * px) {
        let u = clamp(sr / hw, -1.0, 1.0);
        let inside = fill(wz - hw, px);
        let cyl = sqrt(max(1.0 - u * u, 0.0));
        let spec = exp(-((u + 0.45) * (u + 0.45)) / 0.05);

        // Pipe body: neon walls, or a shaded solid tube.
        var body = 0.0;
        if (style == 0u) {
            let e = wz - hw;
            let lw = max(1.1 * px, 0.018);
            let wall = exp(-(e * e) / (lw * lw));
            let halo = max(exp(-abs(e) / select(0.05, 0.03, e < 0.0)) - 0.45, 0.0) * 0.6;
            let sheen = tube_shade * 0.3 * spec * inside;
            body = (1.3 * wall + halo + sheen) * tube_glow;
        } else if (style == 1u) {
            body = inside * (mix(0.55, 0.12 + 0.6 * cyl * cyl, tube_shade) + tube_shade * 0.7 * spec) * tube_glow;
        }

        // Packets: arc coordinate a (one packet per a unit), rotating with the flow.
        let phase = i_param(2u) + slot(0u).x;
        let q = rot2(v - p, dir * phase * (PI / 3.0));
        let raw = 3.0 * atan2(dir * q.y, -q.x) / PI;
        let k = floor(raw);
        let a = raw - k - 0.5;          // -0.5..0.5 along the packet's period
        let s = a * sign(f_param(2u) + 1e-4);  // along, + = the way the packet travels
        let la = r * (PI / 3.0);        // hex units per a unit
        let pid = pcg2d(vec2<u32>(vec2<i32>(cid - HPERIOD * floor(cid / HPERIOD) + vec2<f32>(0.5))) + vec2<u32>(salt, vid * 17u + u32(k + 8.0) * 3u)).x;
        let ph = f32(pid) * 2.3283064e-10;

        // Arrowhead (tip at s = 0.2) + a comet tail fading behind it.
        let th = (0.18 - s) / 0.2;
        let head_d = max(max(abs(sr) - th * 0.7 * hw, (s - 0.18) * la), (-0.02 - s) * la);
        let head = fill(head_d, px * 1.2);
        let tail = select(0.0, max(exp((s + 0.02) * 9.0) - 0.08, 0.0), s < -0.02 && s > -0.4) * exp(-(u * u) / 0.05) * inside;
        var packet = (1.6 * head + 0.5 * tail) * arrows;
        // Dashed rails near both walls, moving with the packets.
        let rail_d = abs(abs(sr) - 0.6 * hw) - max(0.04 * hw, 0.5 * px);
        let seg = abs(fract(2.0 * s + 0.5) - 0.5) - 0.18;
        let rail = fill(max(rail_d, seg * la * 0.5), px);
        packet += rail * dashes * 0.7;

        // Sparkle (high band): a random few packets glint, re-rolled 10× a second.
        let ep = u32(floor((state.time * 10.0) % 4096.0));
        let glint = step(1.0 - 0.35 * state.audio_high * react, hash_u(pid, ep));
        packet *= 1.0 + 2.0 * glint;

        // Drive: the map sets packet density and brightness locally.
        if (sm_amt > 0.0 && sm_mode == M_DRIVE) {
            let fd = min(sm_f * 2.0, 1.0);
            let keep = smoothstep(0.0, 0.15, mix(1.0, fd * 1.15, sm_amt) - ph);
            packet *= keep * mix(1.0, 0.4 + 1.4 * fd, sm_amt);
        }
        if (style == 2u) { packet *= 1.4; }
        // Solid tubes: a packet darkens the tube body under it, so it reads as its own light.
        if (style == 1u) { body *= 1.0 - 0.7 * min(packet, 1.0); packet *= 1.3; }

        // Kick: a bright ring that runs out through the pipes from the centre.
        let front = rn - state.beat_phase * 1.6;
        let ring = exp(-front * front * 160.0) * min(state.onset_low, 1.0) * react;
        let pulse = ring * inside * exp(-(u * u) / 0.2) * 1.1;

        // Edge hook: pipes flare where they cross the wall's own edges.
        var edge_k = 1.0;
        if (edge_glow > 0.0) {
            let ef = conditioning_field(MAP_EDGES_CANNY, uv, 0.004);
            edge_k = 1.0 + edge_glow * 4.0 * smoothstep(0.03, 0.35, ef);
        }

        col += (tube_col * body * edge_k
            + pk_col * packet * (1.0 + 0.5 * (edge_k - 1.0))
            + mix(pk_col, vec3<f32>(1.0), 0.25) * pulse);
    }

    // Tone: hot cores roll to white; the floor stays black.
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
