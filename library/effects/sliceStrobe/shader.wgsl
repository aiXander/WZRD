// sliceStrobe — a generator: each region is cut into slices across its own box (rows,
// columns, or alternating per bar), and a step sequencer strobes a random share of them
// on the beat grid, with breakcore ratchets at the end of every bar (steps ×2, then ×4).
// A lit slice shows the wall's own photo as CRT scanlines (or its line drawing, or a
// 1-bit dither of it), slid sideways along the slice, with hard bright slice edges.
// Kicks light one region whole, rotating through the regions in order.
//
// Dials (f_param): 0 slices, 1 orient, 2 density, 3 rate, 4 roll, 5 fill, 6 decay,
// 7 shift, 8 burst, 9 drive, 10 accent, 11 edges, 12 gain, 13–15 the surface-map trio.
// Colours: 0 ink, 1 accent.
//
// Flash safety: steps are capped at 12/s; every region steps in phase; a slice's content
// is thin (scanlines, lines or dither), so a step changes a small share of the wall; the
// whole-region kick follows the kick (≤ ~2.5/s at dance tempi) and decays.

const MAX_STEPS_PER_S: f32 = 12.0;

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
fn cell_u(v: f32) -> u32 { return u32(i32(floor(v)) + 1048576); }
fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }
fn b2(x: u32, y: u32) -> u32 { return ((x ^ y) & 1u) * 2u + (y & 1u); }
fn bayer4(c: vec2<u32>) -> f32 {
    return (f32(4u * b2(c.x, c.y) + b2(c.x >> 1u, c.y >> 1u)) + 0.5) / 16.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let slices = max(f_param(0u), 1.0);
    let orient = u32(f_param(1u) + 0.5);
    let density = clamp(f_param(2u), 0.0, 1.0);
    let rate = max(f_param(3u), 0.125);
    let roll = clamp(f_param(4u), 0.0, 1.0);
    let fill = u32(f_param(5u) + 0.5);
    let decay = max(f_param(6u), 0.01);
    let shift = clamp(f_param(7u), 0.0, 1.0);
    let burst = max(f_param(8u), 0.0);
    let drive = max(f_param(9u), 0.0);
    let accent = clamp(f_param(10u), 0.0, 1.0);
    let edges = max(f_param(11u), 0.0);
    let gain = f_param(12u);
    let sm_mode = u32(f_param(14u) + 0.5);
    let sm_amt = clamp(f_param(15u), 0.0, 1.0);

    let res = state.resolution.xy;
    let bps = max(state.bpm, 1.0) / 60.0;
    let beats = state.time * bps;
    let bar = floor(beats / 4.0);

    // The sequencer: `rate` steps per beat, ratcheting ×2 then ×4 near the bar's end.
    var r = rate;
    if (roll > 0.0) {
        let bp = fract(beats / 4.0);
        if (bp > 1.0 - 0.25 * roll) { r *= 2.0; }
        if (bp > 1.0 - 0.125 * roll) { r *= 2.0; }
    }
    for (var k = 0; k < 6; k++) { if (r * bps > MAX_STEPS_PER_S) { r *= 0.5; } }
    let s = beats * r;
    let epoch = u32(max(floor(s), 0.0)) % 65536u;
    let since = fract(s) / (r * bps);
    let env = exp(-since / decay);

    // The region's own frame.
    let bb = region_bbox();
    let size = max(bb.zw - bb.xy, vec2<f32>(1e-4));
    let local = (uv - bb.xy) / size;
    var o = orient;
    if (orient == 2u) { o = u32(bar) % 2u; }
    let across = select(local.y, local.x, o == 1u);       // runs across the slices
    let span_px = select(size.y * res.y, size.x * res.x, o == 1u);
    let sidx = floor(across * slices);
    let salt = u32(region_seed() * 65536.0);
    let hs = h3(cell_u(sidx), epoch, salt + 11u);
    let hs2 = h3(cell_u(sidx), epoch, salt + 23u);

    let dens = clamp(density + 0.3 * min(state.audio_mid * drive, 1.0), 0.0, 1.0);
    var lit = select(0.0, 1.0, hs.x < dens);
    // Kick: one region at a time lights whole, in region order.
    let kick = min(state.onset_low * burst, 1.5);
    let turn = u32(max(floor(beats), 0.0)) % max(region_count(), 1u);
    if (kick > 0.0 && turn == region_index()) { lit = max(lit, 0.6 * kick); }
    if (lit <= 0.0) { return vec4<f32>(0.0); }

    // Content, slid along the slice.
    var suv = uv;
    let sh = (hs.y - 0.5) * shift * 0.12;
    if (o == 1u) { suv.y += sh; } else { suv.x += sh * res.y / res.x; }
    let px = uv * res;
    var v = 0.0;
    if (fill == 0u) {
        v = conditioning(MAP_LINEART_XDOG, suv, 0.0).r;
    } else {
        let l = lum(surface_lit(suv, 0.0));
        if (fill == 1u) {
            let line_coord = select(px.y, px.x, o == 1u);
            let scan = step(fract(line_coord / 3.0), 0.4);
            v = pow(clamp(l * 1.3, 0.0, 1.0), 1.6) * scan * 1.2;
        } else {
            let cell = vec2<u32>(vec2<i32>(floor(px / 2.0)) & vec2<i32>(3));
            v = step(bayer4(cell), l * l * 1.4) * 0.8;
        }
    }

    // Hard slice edges: a 1.5-px line at both borders of a lit slice.
    let f = fract(across * slices);
    let edge_px = min(f, 1.0 - f) * span_px / slices;
    let border = (1.0 - smoothstep(0.5, 2.0, edge_px)) * edges;

    let ink = c_param(0u).rgb * c_param(0u).rgb;
    let acc = c_param(1u).rgb * c_param(1u).rgb;
    let tone = select(ink, acc, hs2.x < accent);
    var col = tone * (v + border) * lit * env * (1.0 + 0.5 * kick);

    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(13u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    col = (vec3<f32>(1.0) - exp(-col * 1.5)) * mask * gain;
    col = max(col, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
