// outlineRelay — a generator: light packets race along the wall's outlines in a growth
// order (default: the show's "outlines relay from the clock"), like data running along
// circuit traces. Each packet is a short streak with a white-hot head, its own hue, and an
// RGB-split ghost before and behind it. On the step grid the packets jump (a share of them
// vanish, the whole train skips ahead); ratchets at the end of each bar; kicks shove the
// train forward. Only the outline drawing ever lights: crisp lines on black.
//
// Dials (f_param): 0 field (map), 1 packets, 2 length, 3 speed (∫ bars), 4 rate, 5 roll,
// 6 jump, 7 split, 8 base, 9 detail, 10 hue, 11 spread, 12 burst, 13 gain, 14–16 trio.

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


fn growth_t(map: u32, uv: vec2<f32>) -> f32 {
    let r = conditioning_field(map, uv, 0.0);
    if (r < 0.5 / 255.0) { return 2.0; }
    return (1.0 - r) * 255.0 / 254.0;
}
fn train(x: f32, len: f32, epoch: u32) -> vec2<f32> {
    // (light, packet index) at path coordinate x (packets per unit = 1)
    let idx = floor(x);
    let v = fract(x);
    let on = select(0.0, 1.0, h3(cell_u(idx), epoch, 71u).x < 0.8);
    let a = clamp((v - (1.0 - len)) / max(len, 1e-3), 0.0, 1.0);
    return vec2<f32>(a * a * a * on, idx);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let detail = clamp(f_param(9u), 0.0, 1.0);
    // The outlines read slightly soft and boosted: a 2–3 px trace that packets can ride.
    var line = clamp(conditioning(MAP_REGIONS_OUTLINE, uv, 1.5 / state.resolution.y).r * 2.5, 0.0, 1.0);
    if (detail > 0.0) { line = max(line, detail * conditioning(MAP_LINEART_XDOG, uv, 0.0).r); }
    if (line < 0.02) { return vec4<f32>(0.0); }

    let packets = max(f_param(1u), 1.0);
    let len = clamp(f_param(2u), 0.02, 1.0);
    let rate = f_param(4u);
    let roll = clamp(f_param(5u), 0.0, 1.0);
    let jump = clamp(f_param(6u), 0.0, 1.0);
    let split = clamp(f_param(7u), 0.0, 1.0);
    let base = max(f_param(8u), 0.0);
    let hue = f_param(10u);
    let spread = f_param(11u);
    let burst = max(f_param(12u), 0.0);
    let gain = f_param(13u);
    let sm_mode = u32(f_param(15u) + 0.5);
    let sm_amt = clamp(f_param(16u), 0.0, 1.0);

    let t = growth_t(u32(f_param(0u) + 0.5), uv);
    var col = oklch(0.75, 0.05, hue) * base * line;
    if (t < 1.5) {
        let clk = seq_clock(rate, roll);
        let epoch = u32(max(clk.x, 0.0)) % 65536u;
        let kick = min(state.onset_low * burst, 1.5);
        let ph = i_param(3u) + jump * h3(epoch, 3u, 5u).x * 3.0 + 0.6 * kick;
        let x = t * packets - ph;
        let d = split * 0.12;
        let g = train(x, len, epoch);
        let r = train(x + d, len, epoch).x;
        let b = train(x - d, len, epoch).x;
        let tone = oklch(0.82, 0.16, hue + spread * fract(g.y / packets));
        let head = select(0.0, 1.0, fract(x) > 1.0 - 0.18 * len) * g.x;
        col += (tone * g.x * 2.6 + vec3<f32>(1.0) * head * 1.6
               + vec3<f32>(1.0, 0.18, 0.08) * max(r - g.x, 0.0)
               + vec3<f32>(0.1, 0.75, 1.0) * max(b - g.x, 0.0)) * line * (1.0 + 0.5 * kick);
    }
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(14u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish(col, mask, gain);
}
