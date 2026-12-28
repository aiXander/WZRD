// pannen_vuurwerk: old-year fireworks. Each shell is found by angle, so a burst of any number
// of sparks costs one spark. Floats: 0 shells, 1 speed (integrated), 2 size, 3 fall, 4 hue,
// 5 kick, 6 gain, 7-9 trio.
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
    let n = floor(f_param(0u) + 0.5);
    let t = i_param(1u) * 0.42;
    var col = vec3<f32>(0.0);
    for (var i = 0.0; i < n; i += 1.0) {
        let ph = t + i / n;
        let shot = floor(ph);
        let a = fract(ph);                                   // life of this shell, 0..1
        let h = hash22(vec2<f32>(i * 13.0 + 3.0, shot - 512.0 * floor(shot / 512.0)));
        let h2 = hash22(vec2<f32>(i * 7.0 + 91.0, shot - 512.0 * floor(shot / 512.0) + 9.0));
        let o = vec2<f32>(mix(110.0, 1266.0, fract(h.x * 0.55 + i * 0.618 + shot * 0.31)), mix(70.0, 330.0, h.y));
        let hue = floor(h2.x * 5.0) * 1.256 + f_param(4u);
        let rise = 0.16;
        if (a < rise) {                                      // the rocket climbs the wall
            let u = a / rise;
            let y = mix(780.0, o.y, 1.0 - pow(1.0 - u, 2.2));
            let dx = (p.x - o.x - sin(p.y * 0.05) * 1.5) / 2.6;
            let trail = exp(-dx * dx) * smoothstep(y - 6.0, y, p.y) * exp(-max(p.y - y, 0.0) / 90.0);
            col += vec3<f32>(1.0, 0.72, 0.38) * trail * 1.3;
            continue;
        }
        if (length(p - o) > 560.0 * f_param(2u)) { continue; }
        let u = (a - rise) / (1.0 - rise);
        let big = mix(130.0, 270.0, h2.y) * f_param(2u);
        let grown = 1.0 - exp(-u * 5.5);
        let dim = pow(1.0 - u, 1.4);
        let drop = u * u * 210.0 * f_param(3u);
        let kick = 1.0 + state.onset_low * f_param(5u) * step(u, 0.5) * 1.3;
        let c = max(oklch(0.68, 0.26, hue), vec3<f32>(0.0));
        let gold = vec3<f32>(1.0, 0.55, 0.16);
        for (var s = 0.0; s < 3.0; s += 1.0) {               // three rings: outer, middle, heart
            let count = 41.0 - s * 10.0;
            let q = p - o - vec2<f32>(0.0, drop * (1.0 - s * 0.2));
            let ang = (atan2(q.y, q.x) / TAU + 0.5) * count + s * 0.5 + h.x * 3.0;
            let k = floor(ang);
            let j = hash22(vec2<f32>(k - count * floor(k / count) + s * 31.0, i + shot - 64.0 * floor(shot / 64.0) + 5.0));
            let far = big * (1.0 - s * 0.30) * (0.62 + 0.46 * j.x) * grown;
            let r = length(q);
            let across = (fract(ang) - 0.5) / count * TAU * max(r, 1.0);
            let head = (r - far) / 5.0;
            let w = across / mix(1.6, 3.4, clamp(r / max(far, 1.0), 0.0, 1.0));
            // A fat spark and the streak it leaves behind.
            let spark = exp(-(head * head + w * w));
            let back = far * mix(0.05, 0.72, smoothstep(0.0, 0.6, u));   // the tail burns up behind the spark
            let streak = exp(-w * w) * pow(smoothstep(back, far, r), 1.6) * step(r, far) * exp(-u * 1.6);
            let tw = 0.6 + 0.4 * sin(state.time * (14.0 + j.y * 12.0) + j.x * 50.0);
            col += mix(c, gold, smoothstep(0.35, 0.9, u)) * (spark * 1.1 * mix(1.0, tw, smoothstep(0.25, 0.6, u)) + streak * 1.5) * dim * kick;
            col += vec3<f32>(1.0, 0.95, 0.85) * spark * dim * exp(-u * 3.0);
        }
        let r = length(p - o);
        let flash = exp(-pow(r / (big * 0.85), 2.0) * 1.6) * exp(-u * 9.0);
        col += mix(vec3<f32>(1.0, 0.92, 0.8), c, 0.45) * flash * 0.75 * kick;
    }
    col = (1.0 - exp(-max(col, vec3<f32>(0.0)) * 1.4)) * f_param(6u);
    col = surface_trio(col, uv, 7u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
