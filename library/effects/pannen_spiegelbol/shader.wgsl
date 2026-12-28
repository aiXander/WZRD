// pannen_spiegelbol: a mirror ball in front of the bay window.
// Floats: 0 facets, 1 speed (integrated), 2 soft, 3 colours, 4 hue, 5 kick, 6 gain, 7-9 trio.
#import color
#import hash
#import maps
// The Pannenhuis room on its 1376x768 canvas.
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;
// Where the ceiling meets the curtain, every 86 px.
const CEIL_Y = array<f32, 17>(80.0, 93.0, 107.0, 114.0, 119.0, 124.0, 128.0, 128.0, 126.0, 124.0, 121.0, 114.0, 107.0, 100.0, 90.0, 74.0, 58.0);
fn ceil_y(x: f32) -> f32 {
    let k = clamp(x / 86.0, 0.0, 15.999);
    let i = u32(k);
    return mix(CEIL_Y[i], CEIL_Y[i + 1u], fract(k));
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let near = surface_depth(uv, 0.004);
    // From the ball to this spot of wall; the ceiling leans toward us, the heads hang nearer.
    let up = smoothstep(130.0, 0.0, p.y) * 0.35;
    let d = normalize(vec3<f32>(p.x - 688.0, p.y - 300.0 - up * 260.0, 560.0 - near * 190.0 - up * 240.0));
    let n = max(4.0, floor(f_param(0u)));
    let lat = asin(clamp(d.y, -1.0, 1.0));
    let lon = atan2(d.x, d.z);
    var col = vec3<f32>(0.0);
    let spin = i_param(1u) * 0.35;
    // Two shells of facets, turning at different speeds, so the patches cross.
    for (var s = 0u; s < 2u; s = s + 1u) {
        let fs = f32(s);
        let rows = n * (0.8 + fs * 0.45);
        let la = lat * rows * 0.62 + fs * 0.4;
        let row = floor(la);
        let round_ = max(cos((row + 0.5) / (rows * 0.62)), 0.25);
        let cells = max(3.0, floor(rows * 2.0 * round_));
        let lo = (lon / TAU) * cells * 1.95 + spin * cells * mix(0.16, -0.10, fs) + row * 0.37;
        let cell = floor(lo);
        let h = hash22(vec2<f32>(cell - cells * 40.0 * floor(cell / (cells * 40.0)) + fs * 77.0, row + 60.0));
        let q = vec2<f32>(fract(lo) - 0.5, fract(la) - 0.5) + (h - 0.5) * 0.22;
        // A square mirror, thrown a little askew.
        let a = (h.x - 0.5) * 1.1;
        let e = abs(vec2<f32>(q.x * cos(a) - q.y * sin(a), q.x * sin(a) + q.y * cos(a)));
        let sq = pow(pow(e.x, 3.0) + pow(e.y, 3.0), 0.3333);
        let soft = mix(0.03, 0.26, f_param(2u));
        let spot = 1.0 - smoothstep(0.30 - soft, 0.30 + soft * 0.4, sq);
        let tw = 0.45 + 0.55 * sin(state.time * (0.5 + h.y) + h.x * 40.0);
        let hit = step(0.66, h.y) * state.onset_low * f_param(5u);
        let glit = step(0.85, h.x) * state.audio_high * 0.6;
        let gel = max(oklch(0.62, 0.27, floor(h.x * 4.0) * 1.05 + 0.2 + f_param(4u)), vec3<f32>(0.0));
        let c = mix(vec3<f32>(1.0, 0.95, 0.88), gel, f_param(3u) * step(0.3, h.y));
        col += c * spot * spot * (pow(tw, 2.0) * 1.1 + 0.06 + hit * 1.2 + glit) * step(0.25, h.x + h.y * 0.3) * mix(1.1, 0.5, fs);
    }
    col = (1.0 - exp(-max(col, vec3<f32>(0.0)) * 1.5)) * f_param(6u);
    col = surface_trio(col, uv, 7u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
