// pannen_wakker: the three heads are alive. Eyes open, look around, blink, sometimes all
// look the same way; mouths glow and move with the music.
// Floats: 0 awake, 1 eye_size, 2 wander, 3 blink, 4 talk, 5 skin, 6 speed (integrated), 7 hue,
// 8 gain, 9-11 map trio.
#import color
#import hash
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


// Where the head looks, -1..1, at time t: a jump every beat or so, held between.
fn look(h: u32, t: f32) -> vec2<f32> {
    let rate = 0.62;
    // Every fourth step or so all heads share one target, and it feels like they plot.
    let k = floor(t * rate + f32(h) * 0.37);
    let kk = floor(t * rate * 0.25);
    let together = h1(u32(kk), 7u, 3u) > 0.72;
    var step_i = k;
    var who = h + 1u;
    var f = fract(t * rate + f32(h) * 0.37);
    if (together) { step_i = floor(t * rate); who = 0u; f = fract(t * rate); }
    let a = vec2<f32>(h1(u32(step_i), who, 11u), h1(u32(step_i), who, 23u)) * 2.0 - 1.0;
    let b = vec2<f32>(h1(u32(step_i) + 1u, who, 11u), h1(u32(step_i) + 1u, who, 23u)) * 2.0 - 1.0;
    return mix(a, b, smoothstep(0.86, 1.0, f));
}
// 1 = open, 0 = shut: a quick blink at random, now and then a double one.
fn blink(h: u32, t: f32, amount: f32) -> f32 {
    let x = t * 0.9 + f32(h) * 0.43;
    let k = u32(floor(x));
    if (h1(k, h, 41u) > amount) { return 1.0; }
    let f = fract(x) / 0.9;
    var open = smoothstep(0.0, 0.11, abs(f - 0.2));
    if (h1(k, h, 57u) > 0.7) { open = min(open, smoothstep(0.0, 0.11, abs(f - 0.45))); }
    return open;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let awake = f_param(0u);
    let size = f_param(1u);
    let wander = f_param(2u);
    let blinks = f_param(3u);
    let talk = f_param(4u);
    let skin = f_param(5u);
    let hue = f_param(7u);
    let gain = f_param(8u);
    let t = i_param(6u);
    let p = uv * CANVAS;
    let px = CANVAS.x / max(state.resolution.x, 1.0);
    let h = head_of(p);
    let fh = f32(h);
    // Each head its own colour family, the whole set turned by `hue`.
    let hh = hue + select(select(0.15, 1.45, h == 2u), 0.95, h == 0u);
    let iris_a = oklch(0.80, 0.17, hh);
    let iris_b = oklch(0.60, 0.22, hh - 0.75);

    var col = vec3<f32>(0.0);

    // Skin: a slow breathing glow from the edge, so the head reads as a body around its eyes.
    let inset = region_inset(uv);
    let breathe = 0.65 + 0.35 * sin(t * 1.3 + fh * 2.1);
    let drift = vnoise(p * 0.035 + vec2<f32>(t * 0.21, -t * 0.34 + fh * 7.0));
    col += oklch(0.45, 0.13, hh - 1.6 + drift * 1.4) * skin * breathe * (0.25 + 0.75 * exp(-inset * 45.0)) * (0.5 + drift);

    // Horns, bar and ears: slow rings running out to the tips.
    let lb = limb_at(h, p);
    if (lb.y < 23.0 && !(h == 2u && p.y > 225.0) && lb.x > 0.04) {
        let ring = pow(0.5 + 0.5 * cos((lb.x * 3.5 - t * 0.8 - state.onset_low * 0.3) * TAU), 6.0);
        col += iris_a * ring * skin * (0.35 + 0.6 * state.audio_low);
    }

    let gaze = look(h, t) * wander;
    let lid = blink(h, t, blinks) * awake;
    for (var i = 0u; i < 2u; i = i + 1u) {
        let e = eye_of(h, i);
        if (e.z <= 0.0) { continue; }
        let r = e.z * size;
        let q = (p - e.xy) / r;
        let d = length(q);
        // Almond opening: two arcs that close onto the middle line.
        let arc = sqrt(max(1.0 - q.x * q.x / 1.7, 0.0));
        let open = lid * arc * 1.06;
        let inside = smoothstep(-px / r, px / r, open - abs(q.y)) * step(abs(q.x), 1.3);
        // Lash line: stays as a closed eye when asleep.
        let lash = exp(-pow((abs(q.y) - open) * r / 1.6, 2.0)) * step(abs(q.x), 1.3);
        col += iris_b * lash * 0.9;

        let c = q - gaze * vec2<f32>(0.42, 0.24);
        let cd = length(c);
        let ang = atan2(c.y, c.x);
        // Iris: radial fibres round a slit or round pupil.
        let fib = vnoise(vec2<f32>(ang * 9.0, cd * 3.0 - t * 0.5) + fh * 13.0);
        let iris = 1.0 - smoothstep(0.68, 0.74, cd);
        let dil = 0.24 + 0.14 * state.audio_low + 0.08 * state.onset_low;
        var pd = cd;
        if (h == 1u) { pd = length(c * vec2<f32>(2.4, 0.62)); }      // the bull: slit pupil
        if (h == 2u) { pd = length(c * vec2<f32>(0.75, 1.5)); }      // long ears: flat pupil
        let pupil = smoothstep(dil - 0.04, dil + 0.04, pd);
        let ic = mix(iris_b, iris_a, fib) * (0.55 + 0.9 * exp(-pow((cd - 0.34) * 4.0, 2.0)));
        let white = vec3<f32>(0.62, 0.6, 0.55) * (1.0 - 0.5 * smoothstep(0.6, 1.25, d));
        var eye = mix(white, ic * 1.25, iris) * mix(1.0, pupil, iris);
        eye += vec3<f32>(1.3) * exp(-dot(c - vec2<f32>(-0.2, -0.24), c - vec2<f32>(-0.2, -0.24)) * 55.0);
        col = mix(col, eye, inside);
        // Painted ring round the socket, pulsing outward on a kick.
        let ring = exp(-pow((d - 1.55 - 0.25 * state.onset_low) * r / 2.4, 2.0));
        let beads = 0.55 + 0.45 * cos(atan2(q.y, q.x) * 14.0 + t * 1.6 * (1.0 - 2.0 * f32(i)));
        col += iris_a * ring * beads * 0.75 * awake;
    }

    // Mouth: a lip line that opens with the voice of the music; teeth inside.
    let m = mouth_of(h);
    let q = (p - m.xy) / vec2<f32>(m.z, m.w);
    let voice = clamp(state.audio_mid * 0.55 + state.onset_mid * 0.6 + state.onset_low * 0.35, 0.0, 1.0);
    let murmur = 0.18 + 0.12 * sin(t * 5.3 + fh * 2.0) * sin(t * 2.1 + fh);
    let gape = talk * awake * clamp(murmur + voice, 0.05, 1.0);
    if (abs(q.x) < 1.3 && abs(q.y) < 1.6) {
        let bend = select(-0.28, 0.22, h == 1u) * q.x * q.x;
        let half = gape * max(1.0 - q.x * q.x, 0.0);
        let dy = q.y + bend;
        let lips = exp(-pow((abs(dy) - half) * m.w / 2.6, 2.0)) * (1.0 - smoothstep(0.95, 1.15, abs(q.x)));
        col += oklch(0.68, 0.22, hh - 1.0) * lips * step(0.001, talk) * 1.1;
        let inner = smoothstep(-0.02, 0.05, half - abs(dy));
        let tooth = abs(fract(q.x * 3.2 + 0.5) - 0.5) * 2.0;                 // triangle wave
        let fang = smoothstep(0.0, 0.08, tooth * half * 0.75 - (half - abs(dy)));
        col += (vec3<f32>(0.9, 0.85, 0.7) * fang + oklch(0.35, 0.16, 0.4) * (1.0 - fang)) * inner;
    }

    col = max(col, vec3<f32>(0.0)) * gain;
    col = surface_trio(col, uv, 9u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
