// laserScan — a generator: a few laser beams rake the facade. Each step a new set of
// horizontal and vertical beams lands at random positions and drifts a little; where a
// beam crosses the wall's edges they flare white-hot, and the beam itself shows as a thin
// coloured line in the haze. It reads like a vector laser scanning the building's
// drawing one line at a time. Ratchets at the end of each bar; kicks flare every beam.
//
// Dials (f_param): 0 beams, 1 rate, 2 roll, 3 width, 4 sweep, 5 haze, 6 vertical,
// 7 decay, 8 hue, 9 spread, 10 burst, 11 gain, 12–14 trio.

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
// The sequencer clock: (step index, seconds since the step began, steps per second).
// `rate` steps per beat, ratcheting ×2 then ×4 over the bar's last quarter / eighth (roll).
fn seq_clock(rate: f32, roll: f32) -> vec3<f32> {
    let bps = max(state.bpm, 1.0) / 60.0;
    let beats = state.time * bps;
    let bp = fract(beats / 4.0);
    var r = max(rate, 0.0625);
    if (roll > 0.0) {
        if (bp > 1.0 - 0.25 * roll) { r *= 2.0; }
        if (bp > 1.0 - 0.125 * roll) { r *= 2.0; }
    }
    let s = beats * r;
    return vec3<f32>(floor(s), fract(s) / (r * bps), r * bps);
}
// Beam i of this step: its colour (rgb), where it sits across the canvas in pixels (w)
// and whether it runs vertically. The same for every pixel.
struct Beam { tone: vec3<f32>, pos: f32, vert: bool }
fn beam_at(i: u32, epoch: u32, clk_y: f32, sweep: f32, vertical: f32, hue: f32, spread: f32) -> Beam {
    let res = state.resolution.xy;
    let hb = h3(i, epoch, 29u);
    let hb2 = h3(i, epoch, 31u);
    let vert = hb.x < vertical;
    let pos = (hb.y + (hb2.x - 0.5) * sweep * clk_y * 0.4) * select(res.y, res.x, vert);
    return Beam(oklch(0.78, 0.17, hue + spread * hb2.y), pos, vert);
}
fn beam_epoch(clk: vec3<f32>) -> u32 { return u32(max(clk.x, 0.0)) % 65536u; }

// Slots (shader-memory K12): the beams are pixel-invariant, so they are built once a frame
// here. Slot i < 16 = beam i's (tone, pos), slot 16 + i its vert in x. The w lanes of
// slots 16–25 keep what they were built from (time, rate, roll, sweep, vertical, hue,
// spread, bpm, canvas width, height): `effect()` reads the slots only when all match its
// own and builds the beams per pixel otherwise, as before (a paused transport, when tick
// doesn't run, with a dial ridden; a frame before the first tick).
fn tick(i: u32) -> vec4<f32> {
    let rate = f_param(1u);
    let roll = clamp(f_param(2u), 0.0, 1.0);
    let sweep = f_param(4u);
    let vertical = clamp(f_param(6u), 0.0, 1.0);
    let hue = f_param(8u);
    let spread = f_param(9u);
    let clk = seq_clock(rate, roll);
    let b = beam_at(i & 15u, beam_epoch(clk), clk.y, sweep, vertical, hue, spread);
    if (i < 16u) { return vec4<f32>(b.tone, b.pos); }
    var key = 0.0;
    switch (i) {
        case 16u: { key = state.time; }
        case 17u: { key = rate; }
        case 18u: { key = roll; }
        case 19u: { key = sweep; }
        case 20u: { key = vertical; }
        case 21u: { key = hue; }
        case 22u: { key = spread; }
        case 23u: { key = state.bpm; }
        case 24u: { key = state.resolution.x; }
        case 25u: { key = state.resolution.y; }
        default: {}
    }
    return vec4<f32>(select(0.0, 1.0, b.vert), 0.0, 0.0, key);
}
fn slots_match(rate: f32, roll: f32, sweep: f32, vertical: f32, hue: f32, spread: f32) -> bool {
    return slot(16u).w == state.time && slot(17u).w == rate && slot(18u).w == roll && slot(19u).w == sweep
        && slot(20u).w == vertical && slot(21u).w == hue && slot(22u).w == spread && slot(23u).w == state.bpm
        && slot(24u).w == state.resolution.x && slot(25u).w == state.resolution.y;
}

fn finish(c: vec3<f32>, mask: f32, gain: f32) -> vec4<f32> {
    let col = max((vec3<f32>(1.0) - exp(-c * 1.5)) * mask * gain, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}


fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let beams = u32(clamp(f_param(0u), 1.0, 16.0) + 0.5);
    let rate = f_param(1u);
    let roll = clamp(f_param(2u), 0.0, 1.0);
    let width = max(f_param(3u), 0.5);
    let sweep = f_param(4u);
    let haze = max(f_param(5u), 0.0);
    let vertical = clamp(f_param(6u), 0.0, 1.0);
    let decay = max(f_param(7u), 0.01);
    let hue = f_param(8u);
    let spread = f_param(9u);
    let burst = max(f_param(10u), 0.0);
    let gain = f_param(11u);
    let sm_mode = u32(f_param(13u) + 0.5);
    let sm_amt = clamp(f_param(14u), 0.0, 1.0);

    let res = state.resolution.xy;
    let clk = seq_clock(rate, roll);
    let epoch = beam_epoch(clk);
    let kick = min(state.onset_low * burst, 1.5);
    let env = exp(-clk.y / decay) * 0.85 + 0.15 + 0.6 * kick;
    let edge = conditioning(MAP_EDGES_CANNY, uv, 0.0).r;
    let px = uv * res;

    var col = vec3<f32>(0.0);
    let from_slots = slots_match(rate, roll, sweep, vertical, hue, spread);
    for (var i = 0u; i < 16u; i++) {
        if (i >= beams) { break; }
        var b: Beam;
        if (from_slots) {
            let s = slot(i);
            b = Beam(s.rgb, s.w, slot(16u + i).x > 0.5);
        } else {
            b = beam_at(i, epoch, clk.y, sweep, vertical, hue, spread);
        }
        let c = select(px.y, px.x, b.vert);
        let dpx = abs(c - b.pos);
        let tone = b.tone;
        let core = exp(-dpx / width);
        let beam = exp(-dpx / 0.9) * haze;
        col += tone * (edge * core * 2.6 + beam) + vec3<f32>(1.0) * edge * exp(-dpx / (width * 0.3)) * 0.7;
    }
    col *= env;
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish(col, mask, gain);
}
