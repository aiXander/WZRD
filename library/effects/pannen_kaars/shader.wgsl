// pannen_kaars: each head lit by its own flame that wanders from below the chin to above the
// brow. The real relief of the papier-mache does the shading, so the faces change expression
// as the light moves; a cold second light fills the shadow side.
// Floats: 0 mood, 1 wander, 2 flicker, 3 speed (integrated), 4 height, 5 relief, 6 hue,
// 7 cold, 8 gain, 9-11 map trio.
#import color
#import noise
#import maps
// The three Pannenhuis mask heads, in canvas pixels of the 1376x768 show (marked on surface_lit).
// Which head a pixel is on comes from x, so it works per region, merged or full frame.
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;

fn head_of(p: vec2<f32>) -> u32 {
    if (p.x < 470.0) { return 0u; }          // one-eyed head with the crossbar
    if (p.x < 924.0) { return 1u; }          // striped-horn bull
    return 2u;                               // long ears, open mouth
}
// Eye i of a head: centre.xy, radius; radius 0 = no such eye.
fn eye_of(h: u32, i: u32) -> vec3<f32> {
    if (h == 0u) { if (i == 0u) { return vec3<f32>(302.0, 282.0, 23.0); } return vec3<f32>(0.0); }
    if (h == 1u) { if (i == 0u) { return vec3<f32>(636.0, 319.0, 19.0); } return vec3<f32>(716.0, 319.0, 19.0); }
    if (i == 0u) { return vec3<f32>(1025.0, 265.0, 14.0); }
    return vec3<f32>(1074.0, 264.0, 17.0);
}
fn nose_of(h: u32) -> vec2<f32> {
    if (h == 0u) { return vec2<f32>(299.0, 354.0); }
    if (h == 1u) { return vec2<f32>(678.0, 379.0); }
    return vec2<f32>(1066.0, 309.0);
}
// Mouth: centre.xy, half width, half height when fully open.
fn mouth_of(h: u32) -> vec4<f32> {
    if (h == 0u) { return vec4<f32>(296.0, 423.0, 40.0, 18.0); }
    if (h == 1u) { return vec4<f32>(696.0, 468.0, 27.0, 16.0); }
    return vec4<f32>(1059.0, 389.0, 36.0, 48.0);
}
// Horn / bar / ear i of a head, base then tip.
fn limb_of(h: u32, i: u32) -> vec4<f32> {
    if (h == 0u) { if (i == 0u) { return vec4<f32>(261.0, 245.0, 183.0, 246.0); } return vec4<f32>(341.0, 247.0, 428.0, 249.0); }
    if (h == 1u) { if (i == 0u) { return vec4<f32>(623.0, 248.0, 514.0, 153.0); } return vec4<f32>(708.0, 260.0, 842.0, 194.0); }
    if (i == 0u) { return vec4<f32>(1029.0, 229.0, 1028.0, 164.0); }
    return vec4<f32>(1095.0, 228.0, 1096.0, 160.0);
}
// Nearest limb: (0 base .. 1 tip, distance from its axis in px, which limb).
fn limb_at(h: u32, p: vec2<f32>) -> vec3<f32> {
    var best = vec3<f32>(0.0, 1e4, 0.0);
    for (var i = 0u; i < 2u; i = i + 1u) {
        let s = limb_of(h, i);
        let ab = s.zw - s.xy;
        let t = clamp(dot(p - s.xy, ab) / dot(ab, ab), 0.0, 1.0);
        let d = length(p - s.xy - ab * t);
        if (d < best.y) { best = vec3<f32>(t, d, f32(i)); }
    }
    return best;
}


fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let mood = f_param(0u);
    let wander = f_param(1u);
    let flicker = f_param(2u);
    let height = f_param(4u);
    let relief = f_param(5u);
    let hue = f_param(6u);
    let cold = f_param(7u);
    let gain = f_param(8u);
    let t = i_param(3u);
    let p = uv * CANVAS;
    let h = head_of(p);
    let fh = f32(h);
    let n0 = nose_of(h);

    // The normal: the head's volume from the depth map, its modelling from the fine relief.
    let e = vec2<f32>(2.5 / CANVAS.x, 0.0);
    let f = vec2<f32>(0.0, 2.5 / CANVAS.y);
    let gx = surface_relief(uv + e, 0.004) - surface_relief(uv - e, 0.004);
    let gy = surface_relief(uv + f, 0.004) - surface_relief(uv - f, 0.004);
    let vol = surface_normal(uv, 0.02);
    // The heads hang as rounded bodies: a cylinder across each, which the flat depth map misses.
    let cx = clamp((p.x - n0.x) / 61.0, -0.95, 0.95);
    var n = normalize(vec3<f32>(vol.x + cx * 0.75 - gx * relief * 2.6, vol.y + gy * relief * 2.6, 1.0));

    // The flame: under the chin at mood 1 (menace), above the brow at 0 (calm).
    let sway = vec2<f32>(vnoise(vec2<f32>(t * 0.5, fh * 9.0)) - 0.5, vnoise(vec2<f32>(t * 0.37, fh * 9.0 + 4.0)) - 0.5);
    var lamp = n0 + vec2<f32>(sin(t * 0.53 + fh * 2.1) * 152.0 * wander, mix(-176.0, 164.0, mood));
    lamp += sway * vec2<f32>(90.0, 60.0) * wander;
    let fl = 1.0 - flicker * (0.45 * vnoise(vec2<f32>(state.time * 7.0 + fh * 31.0, 0.0)) + 0.25 * vnoise(vec2<f32>(state.time * 17.0, fh * 3.0)));
    let d = vec3<f32>(lamp.x - p.x, p.y - lamp.y, height * 164.0);
    let dist = length(d);
    let diff = max(dot(n, d / dist), 0.0);
    let fall = 1.0 / (1.0 + pow(dist / 222.0, 2.0));
    let beat = 1.0 + 0.7 * state.onset_low;
    let warm = pow(diff, 2.6) * fall * 3.4 * fl * beat;
    var col = oklch(0.74, 0.17, 0.95 + hue) * warm;
    col += oklch(0.93, 0.06, 1.5 + hue) * pow(diff, 14.0) * fall * 1.3 * fl;      // the hot highlight
    col += oklch(0.50, 0.21, 0.35 + hue) * pow(diff, 1.0) * fall * 0.35;          // ember in the half shadow

    // Cold light from the other side, so the shadow is blue and not gone.
    let back = normalize(vec3<f32>(-clamp(d.x / 70.0, -1.0, 1.0) * 0.85, 0.35, 0.3));
    col += oklch(0.55, 0.19, 4.55 + hue) * pow(max(dot(n, back), 0.0), 2.0) * cold * (0.8 + 0.4 * state.audio_mid);

    // Sockets stay deep, with a coal in each that brightens with the flame's menace.
    for (var i = 0u; i < 2u; i = i + 1u) {
        let ey = eye_of(h, i);
        if (ey.z <= 0.0) { continue; }
        let q = p - ey.xy;
        let de = length(q) / ey.z;
        col *= mix(1.0, smoothstep(0.35, 1.25, de), 0.85);
        let coal = exp(-dot(q - sway * 9.0, q - sway * 9.0) / (7.0 + 9.0 * mood));
        col += oklch(0.86, 0.17, 1.25 + hue) * coal * (0.5 + 1.4 * mood) * fl;
    }
    col = 1.0 - exp(-col * 1.25);
    col = max(col, vec3<f32>(0.0)) * gain;
    col = surface_trio(col, uv, 9u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
