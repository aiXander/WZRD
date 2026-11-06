// dataStream — a generator: the region striped into lanes of streaming binary data, in
// the manner of a data-sonification installation. Fat and razor-thin lanes each scroll
// their own barcode, clock ticks, dotted bits or a segmented level meter at their own speed
// and direction; on the beat grid a share of lanes glitches (inverts, jumps, stretches or
// blanks for one step), lanes re-lay out on their own staggered beats, and a scan bar
// sweeps each bar, inverting what it crosses.
//
// Dials (f_param): 0 lanes, 1 split, 2 density, 3 speed (∫), 4 bit, 5 glitch, 6 rate,
// 7 meters, 8 scan, 9 orient, 10 accent, 11 react, 12 frame, 13 variant, 14 gain,
// 15–17 the surface-map trio. Colours: 0 ink, 1 accent.
//
// Flash safety: glitch steps are capped at 5 per second on the beat grid (the strobeGate
// rule), and lanes re-lay out staggered, never all at once.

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
// Smooth 1D value noise over time, 0..1.
fn vnoise1(x: f32, salt: u32) -> f32 {
    let i = floor(x);
    let f = x - i;
    let a = h1(cell_u(i), salt, 3u);
    let b = h1(cell_u(i + 1.0), salt, 3u);
    return mix(a, b, f * f * (3.0 - 2.0 * f));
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
    let lanes = clamp(f_param(0u), 1.0, 96.0);
    let split = clamp(f_param(1u), 0.0, 1.0);
    let density = clamp(f_param(2u), 0.0, 1.0);
    let bit = max(f_param(4u), 1.0);
    let glitch = clamp(f_param(5u), 0.0, 1.0);
    let meters = clamp(f_param(7u), 0.0, 1.0);
    let scan = clamp(f_param(8u), 0.0, 1.0);
    let vertical = f_param(9u) > 0.5;
    let accent = clamp(f_param(10u), 0.0, 1.0);
    let react = clamp(f_param(11u), 0.0, 1.0);
    let canvas_frame = f_param(12u) > 0.5;
    let variant = u32(max(f_param(13u), 0.0) + 0.5);
    let gain = f_param(14u);
    let sm_mode = u32(f_param(16u) + 0.5);
    let sm_amt = clamp(f_param(17u), 0.0, 1.0);

    var bb = region_bbox();
    var salt = u32(region_seed() * 65536.0) * 7u + variant * 7919u + 29u;
    if (canvas_frame) {
        bb = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        salt = variant * 7919u + 29u;
    }
    let res = state.resolution.xy;
    let bs = max((bb.zw - bb.xy) * res, vec2<f32>(8.0));
    let pp = (uv - bb.xy) * res;
    // a: along the lane (the way data streams), c: across the lanes.
    var a = pp.x;
    var c = pp.y;
    var la = bs.x;
    var lc = bs.y;
    if (vertical) { a = pp.y; c = pp.x; la = bs.y; lc = bs.x; }

    let bps = max(state.bpm, 1.0) / 60.0;
    let beats = state.time * bps;
    var rate = max(f_param(6u), 0.0625);
    for (var k = 0; k < 6; k++) {
        if (rate * bps > MAX_STEPS_PER_S) { rate *= 0.5; }
    }
    let beat_n = u32(max(floor(beats * rate), 0.0));

    // Lanes: slots, each split into 1, 2, 4 or 8 sub-lanes; a slot re-lays out every
    // 8 beats on its own staggered beat.
    let sh = lc / lanes;
    let si = floor(c / sh);
    let siu = cell_u(si);
    let stagger = floor(h1(siu, salt, 41u) * 8.0);
    let lay = u32(max(floor((beats + stagger) / 8.0), 0.0));
    let rs = h3(siu, lay, salt);
    let k_split = exp2(floor(rs.x * 4.0 * split * 0.999));
    let fc = (c / sh - si) * k_split;
    let sub = floor(fc);
    let thick = sh / k_split;                       // lane thickness, px
    let in_lane = (fc - sub) * thick;               // px across the lane
    if (thick >= 3.0 && in_lane < 1.0) { return vec4<f32>(0.0); }   // 1 px gutter
    let lane = pcg3d(vec3<u32>(siu, u32(sub), lay * 131u + salt)).x;
    let r1 = h3(lane, 1u, 7u);
    let r2 = h3(lane, 2u, 11u);

    var dens = density;
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        sm_f = sm_field(uv, select(0.004, 0.02, sm_mode == M_DRIVE));
        if (sm_mode == M_DRIVE) { dens = mix(density, sm_f, sm_amt); }
    }
    if (r1.x > dens) { return vec4<f32>(0.0); }

    // Lane kind: meter, ticks, dotted bits, or (mostly) barcode.
    var kind = 0u;
    if (r1.y < meters) { kind = 3u; }
    else if (r1.z < 0.15) { kind = 1u; }
    else if (r1.z < 0.3) { kind = 2u; }

    // This step's glitch: invert, jump, stretch or blank.
    let gr = h3(lane, beat_n, 53u);
    var ev = 99u;
    if (gr.x < glitch * 0.5) { ev = u32(gr.y * 4.0); }

    let dir = select(-1.0, 1.0, r2.x > 0.5);
    let vel = dir * exp2(fract(r2.x * 9.7) * 4.0 - 1.0) * 20.0;   // 10..160 px/s × speed
    var bw = bit * exp2(floor(r2.y * 3.0));
    if (ev == 2u) { bw *= 4.0; }
    var pa = a + i_param(3u) * vel;
    if (ev == 1u) { pa += gr.z * 4096.0; }

    var v = 0.0;
    if (kind == 0u) {
        v = step(0.5, h1(cell_u(pa / bw), lane, 13u));
    } else if (kind == 1u) {
        // Clock ticks: a thin bar every so often.
        let period = bw * 8.0;
        let cell = floor(pa / period);
        let f = pa - cell * period;
        v = step(f, bw) * step(0.35, h1(cell_u(cell), lane, 17u));
    } else if (kind == 2u) {
        // Dotted bits: square bits with gaps, on lanes thick enough to show them.
        let cell = floor(pa / (bw * 2.0));
        let f = pa - cell * bw * 2.0;
        v = step(0.45, h1(cell_u(cell), lane, 19u)) * step(f, bw * 1.2) * step(1.0, f);
    } else {
        // Segmented level meter from the lane's start; an audio band rides it.
        let band = u32(r2.z * 3.0);
        var lvl = vnoise1(state.time * (1.5 + 3.0 * r2.y), lane) * 0.7 + 0.1;
        let au = select(select(state.audio_high, state.audio_mid, band == 1u), state.audio_low, band == 0u);
        lvl = clamp(mix(lvl, au * 1.1, react * min(au * 4.0, 1.0)), 0.0, 1.0);
        let from_end = r2.x > 0.5;
        let pos = select(a, la - a, from_end) / la;
        let seg = bw * 2.0;
        let f = a - floor(a / seg) * seg;
        v = step(pos, lvl) * step(1.0, f);
    }
    if (ev == 0u) { v = 1.0 - v; }
    if (ev == 3u) { v = 0.0; }

    // Scan bar: a hairline sweeping each bar; the data it has just read glows in its wake.
    // (It brightens what is lit rather than inverting: an inverting band flips enough
    // pixels per frame to count as flashing at fast tempos.)
    var wake = 0.0;
    if (scan > 0.0) {
        let sx = fract(state.bar_phase + h1(salt, 3u, 5u)) * la;
        let behind = fract((sx - a) / la) * la;
        wake = scan * exp(-behind / (0.12 * la));
        if (abs(a - sx) < 1.0) { v = 1.0; wake = 1.0; }
    }

    let ink = c_param(0u).rgb * c_param(0u).rgb;
    let acc = c_param(1u).rgb * c_param(1u).rgb;
    let colour = select(ink, acc, fract(r1.z * 17.3) < accent);
    // Thin lanes run hot, fat ones a touch dimmer: the eye reads them as equal weight.
    let bright = mix(0.7, 1.0, clamp(4.0 / thick, 0.0, 1.0)) * (0.75 + 0.25 * r2.z)
        * mix(1.0 - 0.35 * scan, 1.3, wake);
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
