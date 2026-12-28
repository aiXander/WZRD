// pannen_zeekat: cuttlefish skin. Each head is split down the face into two animals running
// their own display: bands travelling in synchrony, iridescent shimmer, and concentric
// eyespots on the eyes and horns that hold dead still while everything around them moves.
// Floats: 0 bands, 1 speed (integrated), 2 split, 3 shimmer, 4 spots, 5 contrast, 6 hue,
// 7 kick, 8 gain, 9-11 map trio.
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
    let bands = f_param(0u);
    let split = f_param(2u);
    let shimmer = f_param(3u);
    let spots = f_param(4u);
    let contrast = f_param(5u);
    let hue = f_param(6u);
    let kick = f_param(7u);
    let gain = f_param(8u);
    let t = i_param(1u);
    let p = uv * CANVAS;
    let h = head_of(p);
    let fh = f32(h);
    let n = nose_of(h);
    let c = p - n;

    // Which flank: the midline wavers like a living edge.
    let mid = (vnoise(vec2<f32>(p.y * 0.05, t * 0.6 + fh * 3.0)) - 0.5) * 9.0;
    let side = smoothstep(-2.0, 2.0, c.x + mid) * split;
    // Each head changes its mind now and then: the flanks trade displays.
    let swap = smoothstep(-0.08, 0.08, sin(t * 0.21 + fh * 2.3));

    // Four regions of travel per flank, all on one clock, one band visible in each.
    let qy = c.y / 152.0 + (vnoise(p * 0.03 + vec2<f32>(0.0, t * 0.2)) - 0.5) * 0.22;
    let qx = abs(c.x) / 94.0;
    let warp = vnoise(p * 0.055 + vec2<f32>(t * 0.15, fh * 11.0)) - 0.5;
    // Flank A: V bands running down the face. Flank B: rings running out from the nose.
    let va = qy * bands - qx * 0.9 - t * 0.55 + warp * 0.8;
    let vb = length(vec2<f32>(c.x / 82.0, c.y / 123.0)) * bands * 1.25 - t * 0.42 + warp * 1.1;
    let wa = pow(0.5 + 0.5 * cos(va * TAU), mix(1.0, 5.0, contrast));
    let wb = pow(0.5 + 0.5 * cos(vb * TAU), mix(1.0, 5.0, contrast));
    let w = mix(mix(wa, wb, swap), mix(wb, wa, swap), side);

    // Iridescent ground: small platelets that each catch the light at their own angle.
    let cell = vnoise(p * 0.21 + vec2<f32>(t * 0.5, -t * 0.3));
    let fine = vnoise(p * 0.34 - vec2<f32>(t * 0.9, t * 0.4));
    let irid = hue + mix(2.55, 4.6, side) + (cell - 0.5) * 2.4 * shimmer + qy * 0.9;
    let ground = max(oklch(0.48 + 0.3 * fine * shimmer, 0.2, irid), vec3<f32>(0.0));
    let band = max(oklch(0.76, 0.19, hue + mix(1.2, 6.1, side)), vec3<f32>(0.0));
    var col = ground * mix(0.5, 0.08, contrast) * (0.3 + 1.6 * fine * fine) + band * w * (0.55 + 0.45 * cell);

    // A kick: a passing cloud runs over the whole face, darkening then flashing its rim.
    let cp = c.y / 176.0 + c.x / 374.0;
    let front = (1.0 - state.onset_low) * 2.0 - 1.0;
    let cloud = exp(-pow((cp - front) / 0.16, 2.0)) * state.onset_low * kick;
    col = col * (1.0 - 0.7 * cloud) + vec3<f32>(0.7, 0.95, 1.0) * exp(-pow((cp - front - 0.22) / 0.06, 2.0)) * state.onset_low * kick;

    // Eyespots: concentric, unmoving. On the eyes, and one on every horn, bar end and ear.
    for (var i = 0u; i < 4u; i = i + 1u) {
        var centre: vec2<f32>;
        var r: f32;
        if (i < 2u) {
            let e = eye_of(h, i);
            if (e.z <= 0.0) { continue; }
            centre = e.xy; r = e.z * 1.45;
        } else {
            let s = limb_of(h, i - 2u);
            centre = mix(s.xy, s.zw, select(0.6, 0.42, h == 1u)); r = select(14.5, 17.5, h == 1u);
        }
        let d = length(p - centre) / (r * mix(0.55, 1.15, spots));
        if (d < 1.25 && spots > 0.0) {
            let aa = 1.2 / r;
            let gold = oklch(0.84, 0.17, 1.45 + hue);
            let blue = oklch(0.60, 0.22, 4.55 + hue);
            var spot = gold * smoothstep(0.34 - aa, 0.34 + aa, d);           // black pupil, gold iris
            spot *= 1.0 - smoothstep(0.62 - aa, 0.62 + aa, d);               // black ring
            spot = mix(spot, blue, smoothstep(0.78 - aa, 0.78 + aa, d));      // cobalt
            spot = mix(spot, vec3<f32>(0.8), smoothstep(0.98 - aa, 0.98 + aa, d));   // white rim
            spot += vec3<f32>(1.0) * (1.0 - smoothstep(0.08, 0.14, length((p - centre) / r + vec2<f32>(0.12, 0.14))));
            col = mix(col, max(spot, vec3<f32>(0.0)), 1.0 - smoothstep(1.12, 1.25, d));
        }
    }

    col = max(col, vec3<f32>(0.0)) * gain;
    col = surface_trio(col, uv, 9u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
