// contourGate — a clip effect: the clip seen only through the facade's depth bands,
// played by a step sequencer. The relief is sliced into bands of equal depth; every step
// a random set of bands opens and shows the clip (dimmed fill) with its two depth
// contours drawn bright in the clip's own colours; ratchets at the end of every bar, a
// near → far sweep on each downbeat, kicks open half the bands. Where nothing is open the
// clip stays dark (or at `floor`). Needs a depth map (else bottom-up bands).
//
// Dials (f_param): 0 levels, 1 pattern, 2 rate, 3 roll, 4 decay, 5 fill, 6 boost,
// 7 width, 8 ink, 9 floor, 10 sweep, 11 burst, 12 gain, 13–15 trio.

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

fn fx_in(uv: vec2<f32>) -> vec4<f32> { return sample_image(uv); }
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
fn clamp_box(uv: vec2<f32>) -> vec2<f32> { return clamp(uv, box_lo(), box_hi()); }
fn finish_clip(c: vec3<f32>, mask: f32, gain: f32) -> vec4<f32> {
    let col = max(c * mask * gain, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}


fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let levels = max(f_param(0u), 2.0);
    var z = 1.0 - uv.y;
    if (depth_bound()) { z = surface_depth(uv, 0.003); }
    let zl = z * levels;
    let w = max(fwidth(zl), 1e-4);                         // derivatives before the early-out
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }

    let pattern = clamp(f_param(1u), 0.0, 1.0);
    let rate = f_param(2u);
    let roll = clamp(f_param(3u), 0.0, 1.0);
    let decay = max(f_param(4u), 0.01);
    let fill = max(f_param(5u), 0.0);
    let boost = max(f_param(6u), 0.0);
    let width = max(f_param(7u), 0.3);
    let ink = max(f_param(8u), 0.0);
    let floor_ = clamp(f_param(9u), 0.0, 1.0);
    let sweep = max(f_param(10u), 0.0);
    let burst = max(f_param(11u), 0.0);
    let gain = f_param(12u);
    let sm_mode = u32(f_param(14u) + 0.5);
    let sm_amt = clamp(f_param(15u), 0.0, 1.0);

    let clk = seq_clock(rate, roll);
    let epoch = u32(max(clk.x, 0.0)) % 65536u;
    let env = exp(-clk.y / decay);
    let lev = floor(zl);
    let hl = h3(u32(lev + 64.0), epoch, 13u);
    var lit = select(0.0, env, hl.x < pattern);
    let bp = fract(state.time * max(state.bpm, 1.0) / 240.0);
    if (sweep > 0.0 && bp < 0.55) {
        lit = max(lit, (1.0 - smoothstep(0.0, 1.5 / levels, abs(z - (1.0 - bp * 2.0)))) * sweep);
    }
    let kick = min(state.onset_low * burst, 1.5);
    lit = max(lit, kick * step(hl.y, 0.5));
    if (depth_bound() && z <= 0.0) { lit = 0.0; }

    let d = 0.5 - abs(fract(zl) - 0.5);
    let line = 1.0 - smoothstep(0.0, 1.0, d / (w * width));
    let c = fx_in(uv).rgb;
    var col = c * (floor_ + lit * (fill + boost * line)) + vec3<f32>(1.0) * ink * line * lit;
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(13u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); } else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish_clip(col, mask, gain);
}
