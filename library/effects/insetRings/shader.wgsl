// insetRings — a generator: every region drawn as crisp rings of its own shape (equal
// distance from its edge, shrinking toward its heart), played by a step sequencer. Each
// step one ring marches one notch inward and a random set of others flares; ratchets at
// the end of each bar; each ring has an RGB-split ghost just outside it. Kicks send a
// fast front from the rim to the heart. Hue steps ring by ring.
//
// Dials (f_param): 0 rings, 1 pattern, 2 rate, 3 roll, 4 decay, 5 march, 6 width,
// 7 split, 8 hue, 9 spread, 10 burst, 11 gain, 12–14 trio.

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
fn finish(c: vec3<f32>, mask: f32, gain: f32) -> vec4<f32> {
    let col = max((vec3<f32>(1.0) - exp(-c * 1.5)) * mask * gain, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}


fn ring_line(r: f32, w: f32, width: f32) -> f32 {
    let d = 0.5 - abs(fract(r) - 0.5);
    return 1.0 - smoothstep(0.0, 1.0, d / (w * width));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let rings = max(f_param(0u), 1.0);
    let inset = region_inset(uv);
    let r = inset * rings;
    let w = max(fwidth(r), 1e-4);                         // derivatives before the early-out
    if (mask <= 0.0) { return vec4<f32>(0.0); }

    let pattern = clamp(f_param(1u), 0.0, 1.0);
    let rate = f_param(2u);
    let roll = clamp(f_param(3u), 0.0, 1.0);
    let decay = max(f_param(4u), 0.01);
    let march = clamp(f_param(5u), 0.0, 1.0);
    let width = max(f_param(6u), 0.3);
    let split = clamp(f_param(7u), 0.0, 1.0);
    let hue = f_param(8u);
    let spread = f_param(9u);
    let burst = max(f_param(10u), 0.0);
    let gain = f_param(11u);
    let sm_mode = u32(f_param(13u) + 0.5);
    let sm_amt = clamp(f_param(14u), 0.0, 1.0);

    let clk = seq_clock(rate, roll);
    let epoch = u32(max(clk.x, 0.0)) % 65536u;
    let env = exp(-clk.y / decay);
    let idx = floor(r + 0.5);                              // the nearest ring
    let n = u32(rings + 0.5);
    let salt = u32(region_seed() * 65536.0);
    let marcher = select(0.0, 1.0, u32(idx) == epoch % max(n, 1u));
    let rnd = select(0.0, 1.0, h3(u32(idx), epoch, salt + 3u).x < pattern);
    var lit = max(marcher * march, rnd) * env;
    let kick = min(state.onset_low * burst, 1.5);
    let front = exp(-abs(inset - state.beat_phase) * 18.0) * kick;
    lit = max(lit, front);
    if (lit <= 0.001) { return vec4<f32>(0.0); }

    let g = ring_line(r, w, width);
    let s = split * 0.35;
    let rr = ring_line(r - s, w, width);
    let bb = ring_line(r + s, w, width);
    let tone = oklch(0.8, 0.15, hue + spread * idx / rings);
    var col = (tone * g * 1.5 + vec3<f32>(1.0, 0.2, 0.08) * max(rr - g, 0.0)
              + vec3<f32>(0.1, 0.75, 1.0) * max(bb - g, 0.0)) * lit;
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish(col, mask, gain);
}
