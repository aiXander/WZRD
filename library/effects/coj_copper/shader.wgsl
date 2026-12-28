// coj_copper: Copper bars (after the Amiga raster bar): six metallic gradient bars wheel up and down the posts and along the beam, passing in front of and behind each other, in visible colour steps.
// Floats: 0 speed, 1 bars, 2 spread, 3 steps, 4 palette, 5 kick, 6 gain, 7 map, 8 map_mode, 9 map_amount.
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
fn metal(i: u32) -> vec3<f32> {
    let pal = u32(f_param(4u) + 0.5);
    let j = (i + pal * 2u) % 6u;
    if (pal == 3u) { return vec3<f32>(1.0, 0.93, 0.80); }
    if (j == 0u) { return vec3<f32>(1.0, 0.42, 0.06); }
    if (j == 1u) { return vec3<f32>(0.06, 0.30, 1.0); }
    if (j == 2u) { return vec3<f32>(1.0, 0.05, 0.12); }
    if (j == 3u) { return vec3<f32>(0.05, 0.85, 0.45); }
    if (j == 4u) { return vec3<f32>(0.85, 0.10, 0.95); }
    return vec3<f32>(1.0, 0.75, 0.05);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    // Along the wood: posts run down, the beam runs across; post 0-3, beam 4.
    var post = 4.0;
    if (p.x < 106.0) { post = 0.0; } else if (p.x > 424.0 && p.x < 531.0) { post = 1.0; } else if (p.x > 843.0 && p.x < 956.0) { post = 2.0; } else if (p.x > 1276.0) { post = 3.0; }
    let beam = post > 3.5;
    if (beam && (p.y > 500.0 || p.y < 400.0)) { return vec4<f32>(0.0); }          // sill crumbs
    var s = (p.y - 485.0) / 270.0;                   // -1 top .. 1 foot
    var half = f_param(1u) / 270.0;
    if (beam) { s = (fract((p.x - 106.0) / 425.0) * 425.0 - 160.0) / 160.0; half = f_param(1u) / 160.0; }
    let t = i_param(0u) * TAU;
    let k = slot(63u);
    let hit = exp(-k.x * 5.0) * f_param(5u);
    var col = vec3<f32>(0.0);
    var near = -9.0;
    for (var i = 0u; i < 6u; i++) {
        let a = t * 0.5 - f32(i) * f_param(2u) - post * 0.55 + sin(t * 0.125) * f32(i) * 0.25;
        let depth = cos(a);                          // in front or behind, like a wheel seen from the side
        // A kick throws every bar outwards, on a spring.
        let y = sin(a) * (0.80 + 0.55 * hit * cos(k.x * 16.0));
        let h = half * (0.72 + 0.28 * depth) * (1.0 + 1.1 * hit);
        let d = (s - y) / h;
        if (abs(d) > 1.0 || depth < near) { continue; }
        near = depth;
        let shade = floor((1.0 - abs(d)) * f_param(3u) + 0.5) / f_param(3u);       // the copper list: hard steps
        let lit = shade * shade * (0.55 + 0.45 * depth);
        let glint = smoothstep(0.72, 0.95, shade);
        col = metal(i) * lit * 1.35 + vec3<f32>(1.0, 0.96, 0.88) * glint * (0.75 + 1.2 * hit) * (0.6 + 0.4 * depth);
    }
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(6u), uv, 7u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
