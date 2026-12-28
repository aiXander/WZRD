// coj_lantern: San Fernando giant lantern: heads, posts, ceiling and curtain are cells of coloured paper with a bulb behind each; a taped drum turns and rings, petals and spirals run out from the bull.
// Floats: 0 speed, 1 pattern, 2 tape, 3 cells, 4 palette, 5 kick, 6 gain, 7 map, 8 map_mode, 9 map_amount.
#import maps
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;
// Head a pixel is on: 0 one eye + crossbar, 1 bull, 2 long ears.
fn head_of(x: f32) -> u32 { return select(select(2u, 1u, x < 924.0), 0u, x < 470.0); }
// Eye i of a head: centre, radius (0 = none). Pixels of the 1376x768 canvas.
fn eye_of(h: u32, i: u32) -> vec3<f32> {
    if (h == 0u) { return select(vec3<f32>(0.0), vec3<f32>(300.0, 281.0, 23.0), i == 0u); }
    if (h == 1u) { return select(vec3<f32>(716.0, 319.0, 19.0), vec3<f32>(637.0, 319.0, 19.0), i == 0u); }
    return select(vec3<f32>(1073.0, 263.0, 16.0), vec3<f32>(1024.0, 266.0, 15.0), i == 0u);
}
// Mouth: centre, half width, half height.
fn mouth_of(h: u32) -> vec4<f32> {
    if (h == 0u) { return vec4<f32>(296.0, 424.0, 40.0, 18.0); }
    if (h == 1u) { return vec4<f32>(697.0, 468.0, 27.0, 14.0); }
    return vec4<f32>(1057.0, 390.0, 35.0, 46.0);
}
// Slot 63 follows the kick (at most about 170 a minute): (seconds since the last one, count, last onset, 0).
fn kick_step() -> vec4<f32> {
    let s = slot(63u);
    if (slots_age() == 0u) { return vec4<f32>(99.0, 0.0, 1.0, 0.0); }
    let hit = state.onset_low > 0.2 && state.onset_low > s.z + 0.05 && s.x > 0.34;
    return vec4<f32>(select(s.x + state.dt, 0.0, hit), s.y + select(0.0, 1.0, hit), state.onset_low, 0.0);
}

fn tick(i: u32) -> vec4<f32> { if (i == 63u) { return kick_step(); } return vec4<f32>(0.0); }
const NOSE: vec2<f32> = vec2<f32>(678.0, 372.0);

fn paper(k: f32, s: f32) -> vec3<f32> {      // the four or five papers a lantern is glued from
    let i = u32(abs(k * 2.0 + s * 3.0)) % 5u;
    let pal = u32(f_param(4u) + 0.5);
    if (pal == 0u) {
        if (i == 0u) { return vec3<f32>(1.0, 0.05, 0.04); }
        if (i == 1u) { return vec3<f32>(1.0, 0.62, 0.02); }
        if (i == 2u) { return vec3<f32>(0.03, 0.75, 0.16); }
        if (i == 3u) { return vec3<f32>(1.0, 0.92, 0.72); }
        return vec3<f32>(0.05, 0.22, 1.0);
    }
    if (pal == 1u) {
        if (i == 0u) { return vec3<f32>(1.0, 0.04, 0.32); }
        if (i == 1u) { return vec3<f32>(0.02, 0.72, 0.85); }
        if (i == 2u) { return vec3<f32>(1.0, 0.93, 0.80); }
        if (i == 3u) { return vec3<f32>(1.0, 0.30, 0.02); }
        return vec3<f32>(0.42, 0.05, 1.0);
    }
    return select(vec3<f32>(1.0, 0.03, 0.02), vec3<f32>(1.0, 0.90, 0.70), i % 2u == 0u);
}

// The taped drum: does the hairpin of ring k, sector angle a (turns) touch tape at drum time q?
fn tape(prog: u32, k: f32, a: f32, q: f32) -> f32 {
    let duty = f_param(2u);
    var x = 0.0;
    if (prog == 0u) { x = fract(k / 5.0 - q * 0.25); }                                          // rings run out
    else if (prog == 1u) { x = fract(a * 6.0 + q * 0.125 + floor(k / 2.0) * 0.5); }              // petals turn, ring pairs swap
    else if (prog == 2u) { x = fract(a * 3.0 + k / 8.0 - q * 0.125); }                           // a three-arm spiral
    else if (prog == 3u) { x = fract(a * 4.0 + select(-1.0, 1.0, u32(k) % 2u == 0u) * q * 0.125); }   // rings against each other
    else { return step(k * f_param(3u) / 40.0, 1.5 + (2.0 + 18.0 * duty) * abs(cos(a * TAU * 2.5)) * (0.5 - 0.5 * cos(q * TAU / 8.0))); }  // a flower opens and shuts
    return step(x, duty);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let c = conditioning(MAP_REGIONS_COLOR, uv, 0.0).rgb;
    let top = max(c.r, max(c.g, c.b));
    if (top < 0.35) { return vec4<f32>(0.0); }
    // Glass stays black: violet = leaded panes, green = plain panes.
    if ((c.b > 0.9 && c.r > 0.2 && c.g < 0.3) || (c.g > 0.6 && c.r < 0.3 && c.b < 0.3)) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let is1 = c.r > 0.6 && c.b > 0.5;
    let is2 = c.r > 0.5 && c.g > 0.9;
    let is3 = c.g > 0.9 && c.b > 0.6;
    let head = is1 || is2 || is3;
    let h = select(select(2u, 1u, is2), 0u, is1);

    // Cells: rings round a centre, twice as many sectors each time they grow too wide.
    var centre = NOSE;
    var size = f_param(3u);
    if (head) { size *= 0.55; }
    if (is1) { centre = vec2<f32>(299.0, 350.0); }
    if (is3) { centre = vec2<f32>(1057.0, 330.0); }
    let d = p - centre;
    let r = length(d) / size;
    let k = floor(r);
    let a = atan2(d.y, d.x) / TAU + 0.5;
    var n = 6.0;
    if (k >= 1.0) { n = 12.0; }
    if (k >= 4.0) { n = 24.0; }
    if (k >= 9.0) { n = 48.0; }
    if (k >= 18.0) { n = 96.0; }
    let sa = a * n + 0.5 * f32(u32(k) % 2u);
    let s = floor(sa);
    var ring = k;
    // How far out this cell is on the whole lantern, so heads and room run on one drum.
    if (head) { ring = floor(k * 0.55 + select(0.0, length(centre - NOSE) / f_param(3u), !is2)); }
    let mid = (s + 0.5) / n;
    let gap_r = min(fract(r), 1.0 - fract(r)) * size;
    let gap_a = min(fract(sa), 1.0 - fract(sa)) * length(d) * TAU / n;
    let edge = smoothstep(0.8, 2.2, min(gap_r, gap_a));
    let bulb = exp(-3.2 * (pow(fract(r) - 0.5, 2.0) + pow((fract(sa) - 0.5) * min(length(d) * TAU / n / size, 1.4), 2.0)) * 1.6);

    let t = i_param(0u) * 4.0;
    let auto_prog = u32(floor(t / 32.0)) % 5u;
    let prog = select(auto_prog, u32(f_param(1u) + 0.5) - 1u, f_param(1u) > 0.5);
    let q = floor(t * 2.0) * 0.5;                        // the drum clicks round in half beats
    let f = fract(t * 2.0);
    var on = max(tape(prog, ring, mid, q), tape(prog, ring, mid, q - 0.5) * exp(-f * 5.0));
    var light = paper(k, s) * (0.35 + 0.95 * bulb);
    // A kick runs from the bull's nose outwards, all bulbs at once in white heat.
    let kk = slot(63u);
    let dir = vec2<f32>(cos((mid - 0.5) * TAU), sin((mid - 0.5) * TAU));
    let dist = length(centre + dir * (k + 0.5) * size - NOSE) / 34.0;      // whole cells, never half of one
    let wave = step(abs(dist - kk.x * 26.0), 1.3) * min(f_param(5u) * 1.4, 1.0) * exp(-kk.x * 1.2);
    var col = light * on * 1.25 * (1.0 - wave) + vec3<f32>(1.0, 0.93, 0.78) * (0.5 + 0.8 * bulb) * wave;
    col *= edge;

    // Eyes and mouths are cells of their own; the eyes are the last bulbs to go.
    if (head) {
        for (var i = 0u; i < 2u; i++) {
            let e = eye_of(h, i);
            if (e.z <= 0.0) { continue; }
            let de = length(p - e.xy) / (e.z * 1.12);
            if (de > 1.25) { continue; }
            let aa = 1.2 / e.z;
            let white = vec3<f32>(1.25, 1.15, 0.92) * (1.0 - smoothstep(1.0 - aa, 1.0 + aa, de));
            let look = vec2<f32>(cos(floor(q * 0.5) * 1.9), sin(floor(q * 0.5) * 1.9) * 0.6) * e.z * 0.3;
            let pupil = smoothstep(0.40 - aa, 0.40 + aa, length(p - e.xy - look) / e.z);
            col = white * pupil;
        }
        let m = mouth_of(h);
        let qm = (p - m.xy) / m.zw;
        let rm = length(qm);
        let am = 1.4 / min(m.z, m.w);
        if (rm < 1.2) {
            let red = vec3<f32>(1.2, 0.05, 0.05) * (1.0 - smoothstep(1.0 - am, 1.0 + am, rm));
            let teeth = step(0.5, fract(qm.x * 2.0 + 0.25)) * step(abs(qm.y), 0.42) * step(rm, 0.8);
            col = mix(red * smoothstep(0.62, 0.62 + am, rm), vec3<f32>(1.2, 1.1, 0.85), teeth);
        }
    }
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(6u), uv, 7u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
