// reliefStrobe — a generator: the facade's relief (its depth normals) cut into facets by
// the way each surface faces, strobed by a step sequencer. Every step a random set of
// facing directions lights: mouldings, sills, the pediment and the clock's rim flare
// where they face that way, as if a light jumped around the building on the beat. Facet
// borders are crisp lines. Ratchets at the end of each bar; kicks light half the
// directions at once. Hue steps by facing direction. Needs a depth map.
//
// Dials (f_param): 0 facets, 1 tilt, 2 pattern, 3 rate, 4 roll, 5 decay, 6 lines, 7 fill,
// 8 blur, 9 hue, 10 spread, 11 burst, 12 gain, 13–15 trio.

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


fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let facets = max(floor(f_param(0u)), 2.0);
    let blur = max(f_param(8u), 0.0);
    let n = surface_normal(uv, blur);
    let ang = atan2(n.y, n.x);
    let sec_f = (ang + 3.14159265) / 6.2831853 * facets;
    let sector = floor(sec_f);
    let tiltv = length(n.xy);
    let edge_w = fwidth(sector) + fwidth(tiltv) * 8.0;     // derivatives before the early-out
    if (mask <= 0.0) { return vec4<f32>(0.0); }

    let tilt = max(f_param(1u), 0.001);
    let pattern = clamp(f_param(2u), 0.0, 1.0);
    let rate = f_param(3u);
    let roll = clamp(f_param(4u), 0.0, 1.0);
    let decay = max(f_param(5u), 0.01);
    let lines = max(f_param(6u), 0.0);
    let fill = max(f_param(7u), 0.0);
    let hue = f_param(9u);
    let spread = f_param(10u);
    let burst = max(f_param(11u), 0.0);
    let gain = f_param(12u);
    let sm_mode = u32(f_param(14u) + 0.5);
    let sm_amt = clamp(f_param(15u), 0.0, 1.0);

    let tilted = smoothstep(tilt, tilt * 2.5 + 0.02, tiltv);
    if (tilted <= 0.0) { return vec4<f32>(0.0); }
    let clk = seq_clock(rate, roll);
    let epoch = u32(max(clk.x, 0.0)) % 65536u;
    let env = exp(-clk.y / decay);
    let hs = h3(u32(sector + 64.0), epoch, 13u);
    var lit = select(0.0, env, hs.x < pattern);
    let kick = min(state.onset_low * burst, 1.5);
    lit = max(lit, kick * step(hs.y, 0.5));
    if (lit <= 0.001) { return vec4<f32>(0.0); }

    let border = clamp(edge_w * 1.5, 0.0, 1.0);
    let tone = oklch(0.8, 0.15, hue + spread * sector / facets);
    var col = tone * lit * tilted * (fill * tiltv * 2.0 + lines * border * 1.5);
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(13u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish(col, mask, gain);
}
