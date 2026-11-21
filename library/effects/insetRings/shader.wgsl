// insetRings — a generator: every region drawn as crisp rings of its own shape (equal
// distance from its edge, shrinking toward its heart), played by a step sequencer. Each
// step one ring marches one notch inward and a random set of others flares; ratchets at
// the end of each bar; each ring has an RGB-split ghost just outside it. Kicks send a
// fast front from the rim to the heart. Hue steps ring by ring.
//
// Dials (f_param): 0 rings, 1 pattern, 2 rate, 3 roll, 4 decay, 5 march, 6 width,
// 7 split, 8 hue, 9 spread, 10 burst, 11 gain, 12–14 trio.

#import color
#import hash
#import light
#import time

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
