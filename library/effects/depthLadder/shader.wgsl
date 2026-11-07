// depthLadder — a generator: the facade sliced into bands of equal depth (its relief,
// near to far), played as a step sequencer. Every 16th a new random pattern of depth
// bands fires: each lit band shows its two depth contours as crisp lines plus the show's depth-contour map (fill adds a
// diagonal hatch), and the bands stutter faster at the end of each bar (ratchets ×2,
// ×4). On every downbeat a sweep climbs the ladder from the nearest band to the
// farthest. Kicks fire half the bands at once. Warm hues by depth.
//
// Dials (f_param): 0 levels, 1 pattern, 2 glitch, 3 rate, 4 roll, 5 decay, 6 fill,
// 7 line, 8 sweep, 9 burst, 10 drive, 11 hue, 12 spread, 13 gain, 14–16 the surface-map trio.
// glitch 1 = strobing steps + ratchets; 0 = one step per beat, no ratchets, soft kicks,
// bands crossfading between patterns instead of flashing.
//
// Without a depth map it falls back to bottom-up bands (depth_bound()).
// Flash safety: steps capped at 12/s; a lit band is lines + a sparse hatch.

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

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let levels = max(f_param(0u), 2.0);
    // Depth and its derivative before any early return (constant-width lines).
    var z = 1.0 - uv.y;
    if (depth_bound()) { z = surface_depth(uv, 0.003); }
    let zl = z * levels;
    let w = max(fwidth(zl), 1e-4);
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    if (depth_bound() && z <= 0.0) { return vec4<f32>(0.0); }

    let pattern = clamp(f_param(1u), 0.0, 1.0);
    let g = clamp(f_param(2u), 0.0, 1.0);
    let rate = max(f_param(3u), 0.25);
    let roll = clamp(f_param(4u), 0.0, 1.0) * g;
    let decay = max(f_param(5u), 0.01);
    let fill = max(f_param(6u), 0.0);
    let line_k = max(f_param(7u), 0.0);
    let sweep = max(f_param(8u), 0.0);
    let burst = max(f_param(9u), 0.0);
    let drive = max(f_param(10u), 0.0);
    let hue = f_param(11u);
    let spread = f_param(12u);
    let gain = f_param(13u);
    let sm_mode = u32(f_param(15u) + 0.5);
    let sm_amt = clamp(f_param(16u), 0.0, 1.0);

    let bps = max(state.bpm, 1.0) / 60.0;
    let beats = state.time * bps;
    let bp = fract(beats / 4.0);
    // Calm end: halve the step rate twice (stays on the beat grid).
    var r = rate * exp2(-round(2.0 * (1.0 - g)));
    if (roll > 0.0) {
        if (bp > 1.0 - 0.25 * roll) { r *= 2.0; }
        if (bp > 1.0 - 0.125 * roll) { r *= 2.0; }
    }
    for (var k = 0; k < 6; k++) { if (r * bps > MAX_STEPS_PER_S) { r *= 0.5; } }
    let s = beats * r;
    let epoch = u32(max(floor(s), 0.0)) % 65536u;
    let since = fract(s) / (r * bps);
    let env = exp(-since / decay);

    let lev = floor(zl);
    let hl = h3(u32(lev + 64.0), epoch, 13u);
    let dens = clamp(pattern + 0.25 * min(state.audio_mid * drive, 1.0), 0.0, 1.0);
    let strobe = select(0.0, env, hl.x < dens);
    // Calm: crossfade from the previous step's pattern to this one over the whole step.
    let hp = h3(u32(lev + 64.0), (epoch + 65535u) % 65536u, 13u);
    let xf = smoothstep(0.0, 1.0, fract(s));
    let calm = 0.7 * mix(select(0.0, 1.0, hp.x < dens), select(0.0, 1.0, hl.x < dens), xf);
    var lit = mix(calm, strobe, g);

    // Downbeat sweep: near (top level) → far over the first half of the bar.
    let front = 1.0 - bp * 2.0;
    if (sweep > 0.0 && bp < 0.55) {
        let band = 1.0 - smoothstep(0.0, 1.5 / levels, abs(z - front));
        lit = max(lit, band * sweep);
    }
    // Kick: another half of the bands fires with it.
    let kick = min(state.onset_low * burst, 1.5) * mix(0.25, 1.0, g);
    lit = max(lit, kick * step(hl.y, 0.5));
    if (lit <= 0.001) { return vec4<f32>(0.0); }

    // The band's two contours (constant width) and a sparse diagonal hatch.
    let d = 0.5 - abs(fract(zl) - 0.5);
    let line = 1.0 - smoothstep(0.0, 1.0, d / (w * 1.4));
    let px = uv * state.resolution.xy;
    let hatch = step(fract((px.x + px.y) / 7.0), 0.22);
    var map_lines = 0.0;
    if (conditioning_bound(MAP_DEPTH_CONTOURS)) {
        map_lines = conditioning(MAP_DEPTH_CONTOURS, uv, 0.0).r;
    }
    let tone = oklch(0.82, 0.15, hue + spread * lev / levels);
    var col = tone * lit * ((line * 1.4 + map_lines) * line_k + hatch * fill) * (1.0 + 0.5 * kick);

    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(14u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    col = (vec3<f32>(1.0) - exp(-col * 1.5)) * mask * gain;
    col = max(col, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
