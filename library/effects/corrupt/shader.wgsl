// corrupt — a generator: the region chopped into rectangles like a corrupted frame
// buffer, each block filled with its own 1-bit data texture (static, scanlines, barcode,
// checker, dithered ramp, pixel-sort smear, data cells, wireframe), the chop re-rolled on
// the beat grid while every block's texture keeps crawling between hits.
//
// Dials (f_param): 0 chop, 1 rate, 2 hold, 3 density, 4 grain, 5 scroll (∫), 6 fizz,
// 7 tear, 8 gap, 9 accent, 10 invert, 11 kick, 12 frame, 13 variant, 14 gain,
// 15–17 the surface-map trio. Colours: 0 ink, 1 accent.
//
// Flash safety: a re-chop flips a large share of the frame at once, so the step rate is
// halved (staying on the beat grid) until it is at most 5 steps/s = 2.5 flashes/s, at any
// tempo and dial (the strobeGate rule). The crawl between steps is continuous motion, which
// `check_flash` does not count as flashing.

const MAX_STEPS_PER_S: f32 = 5.0;

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn h3(a: u32, b: u32, c: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(a, b, c))) * 2.3283064e-10;
}
fn h1(a: u32, b: u32, c: u32) -> f32 {
    return f32(pcg3d(vec3<u32>(a, b, c)).x) * 2.3283064e-10;
}
fn cell_u(v: f32) -> u32 {
    return u32(i32(floor(v)) + 1048576);
}
// Ordered dither threshold, 8×8 Bayer, 0..1.
fn b2(x: u32, y: u32) -> u32 {
    return ((x ^ y) & 1u) * 2u + (y & 1u);
}
fn bayer8(c: vec2<u32>) -> f32 {
    let v = 16u * b2(c.x, c.y) + 4u * b2(c.x >> 1u, c.y >> 1u) + b2(c.x >> 2u, c.y >> 2u);
    return (f32(v) + 0.5) / 64.0;
}

// ── The surface-map trio: f_param 15 map, 16 mode, 17 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_DRIVE: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(15u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let chop = u32(clamp(f_param(0u), 0.0, 7.0) + 0.5);
    let hold = clamp(f_param(2u), 0.0, 1.0);
    let density = clamp(f_param(3u), 0.0, 1.0);
    let grain = max(f_param(4u), 1.0);
    let fizz = max(f_param(6u), 0.0);
    let tear = clamp(f_param(7u), 0.0, 1.0);
    let gap = max(f_param(8u), 0.0);
    let accent = clamp(f_param(9u), 0.0, 1.0);
    let invert = clamp(f_param(10u), 0.0, 1.0);
    let kick = max(f_param(11u), 0.0);
    let canvas_frame = f_param(12u) > 0.5;
    let variant = u32(max(f_param(13u), 0.0) + 0.5);
    let gain = f_param(14u);
    let sm_mode = u32(f_param(16u) + 0.5);
    let sm_amt = clamp(f_param(17u), 0.0, 1.0);

    // Frame: the region's own box (its own layout per region) or one canvas.
    var bb = region_bbox();
    var salt = u32(region_seed() * 65536.0) * 7u + variant * 7919u + 13u;
    if (canvas_frame) {
        bb = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        salt = variant * 7919u + 13u;
    }
    let res = state.resolution.xy;
    let bs = max((bb.zw - bb.xy) * res, vec2<f32>(8.0));   // box in projector pixels
    var p = (uv - bb.xy) * res;                             // pixel in the box

    // The beat grid, halved until it is flash-safe.
    let bps = max(state.bpm, 1.0) / 60.0;
    var rate = max(f_param(1u), 0.0625);
    for (var k = 0; k < 6; k++) {
        if (rate * bps > MAX_STEPS_PER_S) { rate *= 0.5; }
    }
    let beat_n = u32(max(floor(state.time * bps * rate), 0.0));
    let slow = beat_n / 4u;

    // Tear: horizontal bands slip sideways (re-rolled 12× a second); a kick tears harder.
    let kick_t = min(state.onset_low * kick, 1.5);
    let tear_amt = tear + 0.6 * kick_t;
    if (tear_amt > 0.0) {
        let te = u32(floor((state.time * 12.0) % 65536.0));
        let bh = 6.0 + 30.0 * h1(cell_u(p.y / 48.0), te, salt + 5u);
        let tr = h3(cell_u(p.y / bh), te, salt + 7u);
        if (tr.x < 0.16 * min(tear_amt, 1.0)) {
            p.x += (tr.y - 0.5) * bs.x * 0.5 * min(tear_amt, 1.0);
            p.x -= bs.x * floor(p.x / bs.x);
        }
    }

    // Chop: a k-d split of the box, one level per chop; a node re-rolls each step unless
    // it holds (then it keeps its layout for 4 steps).
    var lo = vec2<f32>(0.0);
    var hi = bs;
    var id = salt;
    var ep = beat_n;
    for (var l = 0u; l < 7u; l++) {
        if (l >= chop) { break; }
        let held = h1(id, slow, 3u) < hold;
        ep = select(beat_n, slow * 4u + 1000003u, held);
        let r = h3(id, ep, 17u + l);
        if (l >= 2u && r.z < 0.15) { break; }
        let size = hi - lo;
        var along_x = size.x * 0.75 > size.y;
        if (r.x > 0.75) { along_x = !along_x; }
        let t = (floor(r.y * 5.0) + 1.0) / 6.0;            // splits snap to sixths: a grid feel
        if (along_x) {
            if (size.x < 24.0) { break; }
            let m = floor(lo.x + size.x * t);
            let side = select(1u, 0u, p.x < m);
            if (side == 0u) { hi.x = m; } else { lo.x = m; }
            id = pcg3d(vec3<u32>(id, side, l)).x;
        } else {
            if (size.y < 24.0) { break; }
            let m = floor(lo.y + size.y * t);
            let side = select(1u, 0u, p.y < m);
            if (side == 0u) { hi.y = m; } else { lo.y = m; }
            id = pcg3d(vec3<u32>(id, side, l + 8u)).x;
        }
    }

    // Leaf: gutters, then its roll (fill type, colour, speed, grain, brightness).
    let q = p - lo;
    let ts = hi - lo;
    let edge = min(min(q.x, q.y), min(ts.x - q.x, ts.y - q.y));
    if (edge < gap * 0.5) { return vec4<f32>(0.0); }
    let r1 = h3(id, ep, 99u);
    let r2 = h3(id, ep, 131u);

    var dens = density;
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_DRIVE) {
            // Whole blocks light where the wall's field is bright: read it at the block's centre.
            let c_uv = bb.xy + (lo + 0.5 * ts) / res;
            dens = mix(density, sm_field(c_uv, 0.02), sm_amt);
        } else {
            sm_f = sm_field(uv, 0.004);
        }
    }
    if (r1.x > dens) { return vec4<f32>(0.0); }

    let kind = u32(r1.y * 8.0);
    let g = grain * exp2(floor(r2.y * 3.0));                // per-block grain: ×1, ×2, ×4
    let sp = select(-1.0, 1.0, r2.x > 0.5) * (0.4 + 1.6 * fract(r2.x * 7.31));
    let s = i_param(5u) * 60.0 * sp;                       // scroll, pixels
    let fz = u32(floor((state.time * fizz) % 65536.0));     // the static's own re-roll
    var v = 0.0;
    if (kind == 0u) {
        // Static.
        let c = floor(vec2<f32>(q.x, q.y + s) / g);
        v = step(0.5, h1(cell_u(c.x), cell_u(c.y), id ^ (fz * 2654435761u)));
    } else if (kind == 1u) {
        // Scanlines.
        let period = g * 2.0 + 1.0;
        v = step(fract((q.y + s) / period), 0.5);
    } else if (kind == 2u) {
        // Barcode: random bars, runs of them make the wide ones.
        v = step(0.45, h1(cell_u((q.x + s) / g), id, 7u));
    } else if (kind == 3u) {
        // Checker.
        let c = floor(vec2<f32>(q.x + s, q.y) / (g * 2.0));
        v = f32((i32(c.x) + i32(c.y)) & 1);
    } else if (kind == 4u) {
        // A ramp dithered to 1 bit, its phase crawling.
        let along = select(q.y / ts.y, q.x / ts.x, r2.z > 0.5);
        let ramp = fract(along + s / max(ts.x, ts.y) * 0.5);
        let c = vec2<u32>(floor(q / max(g * 0.5, 1.0)));
        v = step(bayer8(c), ramp * ramp);
    } else if (kind == 5u) {
        // Smear: every row one bright run, like a pixel sort.
        let row = cell_u(q.y / g);
        let rr = h3(row, id, 23u);
        let len = ts.x * (0.1 + 0.8 * rr.x * rr.x);
        let x0 = fract(rr.y + s * 0.004 * (0.5 + rr.z)) * (ts.x + len) - len;
        v = step(x0, q.x) * step(q.x, x0 + len) * step(0.25, rr.z);
    } else if (kind == 6u) {
        // Data cells: a sparse grid of blocks blinking on the beat.
        let cg = g * 3.0;
        let c = floor((q - vec2<f32>(0.0, s * 0.25)) / cg);
        let f = (q - vec2<f32>(0.0, s * 0.25)) - c * cg;
        let on = step(0.55, h1(cell_u(c.x), cell_u(c.y), id + beat_n * 31u));
        v = on * step(1.0, f.x) * step(1.0, f.y);
    } else {
        // Wireframe: the block's outline and diagonals.
        let lw = 1.5;
        let border = step(edge - gap * 0.5, lw);
        let n = q / ts;
        let diag = min(abs(n.x - n.y), abs(n.x + n.y - 1.0)) * min(ts.x, ts.y);
        v = max(border, step(diag, lw * 0.7));
    }
    // A share of blocks inverts (not the wireframe: an inverted one is a solid block).
    if (kind != 7u && fract(r1.z * 13.7) < invert) { v = 1.0 - v; }

    let ink = c_param(0u).rgb * c_param(0u).rgb;
    let acc = c_param(1u).rgb * c_param(1u).rgb;
    let colour = select(ink, acc, r1.z < accent);
    let bright = 0.55 + 0.45 * r2.z;
    var col = colour * (v * bright);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
