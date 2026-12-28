// pannen_carnaval: folk face paint that follows each head. White line drawing first, then
// colour breaks out of the lines from the nose outward: petals round the eyes, bands along
// horns, bar and ears, chevrons down the snout.
// Floats: 0 paint, 1 cycle, 2 petals, 3 bands, 4 march (integrated), 5 hue, 6 kick, 7 grain,
// 8 gain, 9-11 map trio.
#import color
#import noise
#import maps
// The three Pannenhuis mask heads, in canvas pixels of the 1376x768 show (marked on surface_lit).
// Which head a pixel is on comes from x, so it works per region, merged or full frame.
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;

fn head_of(p: vec2<f32>) -> u32 {
    if (p.x < 500.0) { return 0u; }          // one-eyed head with the crossbar
    if (p.x < 880.0) { return 1u; }          // striped-horn bull
    return 2u;                               // long ears, open mouth
}
// Eye i of a head: centre.xy, radius; radius 0 = no such eye.
fn eye_of(h: u32, i: u32) -> vec3<f32> {
    if (h == 0u) { if (i == 0u) { return vec3<f32>(362.0, 311.0, 19.0); } return vec3<f32>(0.0); }
    if (h == 1u) { if (i == 0u) { return vec3<f32>(640.0, 339.0, 16.0); } return vec3<f32>(697.0, 340.0, 16.0); }
    if (i == 0u) { return vec3<f32>(973.0, 288.0, 12.0); }
    return vec3<f32>(1006.0, 286.0, 15.0);
}
fn nose_of(h: u32) -> vec2<f32> {
    if (h == 0u) { return vec2<f32>(360.0, 372.0); }
    if (h == 1u) { return vec2<f32>(668.0, 385.0); }
    return vec2<f32>(1002.0, 325.0);
}
// Mouth: centre.xy, half width, half height when fully open.
fn mouth_of(h: u32) -> vec4<f32> {
    if (h == 0u) { return vec4<f32>(360.0, 430.0, 34.0, 15.0); }
    if (h == 1u) { return vec4<f32>(672.0, 462.0, 23.0, 14.0); }
    return vec4<f32>(1004.0, 396.0, 31.0, 42.0);
}
// Horn / bar / ear i of a head, base then tip.
fn limb_of(h: u32, i: u32) -> vec4<f32> {
    if (h == 0u) { if (i == 0u) { return vec4<f32>(326.0, 282.0, 254.0, 282.0); } return vec4<f32>(391.0, 281.0, 460.0, 282.0); }
    if (h == 1u) { if (i == 0u) { return vec4<f32>(624.0, 282.0, 531.0, 193.0); } return vec4<f32>(699.0, 288.0, 815.0, 235.0); }
    if (i == 0u) { return vec4<f32>(980.0, 256.0, 976.0, 195.0); }
    return vec4<f32>(1029.0, 256.0, 1033.0, 195.0);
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


fn pot(i: f32, hue: f32) -> vec3<f32> {
    let k = u32(i - floor(i / 5.0) * 5.0);
    var c = vec3<f32>(0.60, 0.22, 0.55);                 // vermilion
    if (k == 1u) { c = vec3<f32>(0.82, 0.17, 1.45); }    // ochre
    if (k == 2u) { c = vec3<f32>(0.52, 0.20, 4.60); }    // ultramarine
    if (k == 3u) { c = vec3<f32>(0.70, 0.17, 2.75); }    // emerald
    if (k == 4u) { c = vec3<f32>(0.62, 0.25, 6.05); }    // magenta
    return max(oklch(c.x, c.y, c.z + hue), vec3<f32>(0.0));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let paint_dial = f_param(0u);
    let cycle = f_param(1u);
    let petals = f_param(2u);
    let bands = f_param(3u);
    let hue = f_param(5u);
    let kick = f_param(6u);
    let grain = f_param(7u);
    let gain = f_param(8u);
    let t = i_param(4u);
    let p = uv * CANVAS;
    let h = head_of(p);
    let fh = f32(h);
    let n = nose_of(h);
    // A hand-painted wobble on every line.
    let w = vec2<f32>(vnoise(p * 0.11), vnoise(p * 0.11 + 19.0)) - 0.5;
    let q = p + w * 3.2;

    // `v` counts bands: whole numbers are the drawn lines, floor(v) picks the pot.
    var v = 0.0;
    var fine = 0.0;          // second-order detail: dots inside a band
    let lb = limb_at(h, q);
    let limb_r = select(17.0, 14.0, h == 2u) * (1.0 - select(0.0, 0.55 * lb.x, h == 1u)) + 4.0;
    var nearest = 1e4; var ei = 0u;
    for (var i = 0u; i < 2u; i = i + 1u) {
        let e = eye_of(h, i);
        if (e.z <= 0.0) { continue; }
        let d = length(q - e.xy) / e.z;
        if (d < nearest) { nearest = d; ei = i; }
    }
    if (lb.y < limb_r && !(h == 2u && q.y > 258.0) && !(h == 1u && lb.x < 0.02) && !(h == 0u && lb.x < 0.02)) {
        // Horns, bar, ears: rings that march from the root to the tip.
        v = lb.x * bands * 1.5 - t * 0.7 + lb.z * 0.5;
        fine = 0.5 + 0.5 * cos(atan2(q.y - limb_of(h, u32(lb.z)).y, q.x - limb_of(h, u32(lb.z)).x) * 40.0);
    } else if (nearest < 2.5) {
        // Flower round each eye: scalloped petals, turning against each other.
        let e = eye_of(h, ei);
        let c = q - e.xy;
        let a = atan2(c.y, c.x) + t * 0.22 * (1.0 - 2.0 * f32(ei));
        let lobe = 1.0 + 0.24 * abs(sin(a * petals * 0.5));
        v = nearest / lobe * 2.3 - t * 0.5;
        fine = smoothstep(0.55, 0.9, cos(a * petals * 2.0));
    } else {
        // The rest of the face: chevrons running down the snout, mirrored about the nose.
        let c = q - n;
        let x = abs(c.x);
        v = (c.y - x * 0.95) / 17.0 - t * 0.8 + fh * 1.7;
        fine = smoothstep(0.6, 0.95, cos(x * 0.62) * cos(c.y * 0.62));
    }

    let id = floor(v);
    let fr = fract(v);
    let aa = max(fwidth(v), 0.02);
    // Distance to the drawn line between two bands, in bands.
    let edge = min(fr, 1.0 - fr);
    let line = 1.0 - smoothstep(0.07, 0.07 + aa * 1.5, edge);
    let gap = smoothstep(0.13, 0.13 + aa * 1.5, edge);

    // Colour breaks out from the nose: a ragged front riding `paint` (or cycling by itself).
    let dist = length((p - n) * vec2<f32>(1.0, 0.8)) / 135.0 + (vnoise(p * 0.06 + fh * 5.0) - 0.5) * 0.35;
    let auto_p = 0.5 - 0.5 * cos(t * 0.45 + fh * 0.9);
    let amount = mix(paint_dial, auto_p, cycle);
    let front = amount * 2.25 - 0.1;
    let filled = smoothstep(0.0, 0.07, front - dist);
    let wet = exp(-pow((front - dist) / 0.06, 2.0)) * step(0.01, amount) * step(amount, 0.99);

    var body = pot(id + fh * 2.0 + floor(t * 0.13), hue) * (0.75 + 0.25 * sin(fr * 3.14159));
    body = mix(body, vec3<f32>(0.95, 0.9, 0.75), fine * 0.75);
    let bristle = 1.0 - grain * 0.7 * vnoise(vec2<f32>(v * 9.0, (p.x - p.y) * 0.45));
    var col = body * bristle * gap * filled;
    // The pencil drawing: white, under the paint, thinner once the colour is in.
    col += vec3<f32>(0.85, 0.88, 0.95) * line * mix(0.95, 0.12, filled);
    col += pot(id + 1.0, hue) * wet * 1.1;
    // A kick sends a bright wave from the nose through the paint.
    let r = length(p - n) / 135.0;
    let wave = exp(-pow((r - (1.0 - state.onset_low) * 1.2) / 0.09, 2.0)) * state.onset_low;
    col *= 1.0 + kick * wave * 1.8;

    // Eyes stay dark in the middle with one spark, so the flowers look back.
    for (var i = 0u; i < 2u; i = i + 1u) {
        let e = eye_of(h, i);
        if (e.z <= 0.0) { continue; }
        let d = length(p - e.xy) / e.z;
        col *= smoothstep(0.55, 0.68, d);
        col += vec3<f32>(1.0, 0.85, 0.45) * exp(-pow((d - 0.66) * 7.0, 2.0));
        col += vec3<f32>(1.2) * exp(-dot(p - e.xy + e.z * 0.18, p - e.xy + e.z * 0.18) / 7.0);
    }

    col = max(col, vec3<f32>(0.0)) * gain;
    col = surface_trio(col, uv, 9u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
