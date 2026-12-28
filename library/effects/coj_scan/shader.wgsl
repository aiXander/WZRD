// coj_scan: Scan-processed heads (after the Rutt/Etra): each head is drawn only by horizontal phosphor lines lifted by its real relief; the open mouth carries a scope trace.
// Floats: 0 lines, 1 lift, 2 bow, 3 collapse, 4 dropout, 5 phosphor, 6 beam, 7 speed, 8 kick, 9 gain, 10 map, 11 map_mode, 12 map_amount.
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

// Slot 62: the stare, eased. Slot 63: the kick.
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i == 62u) {
        let want = sin(floor(i_param(7u) * 1.0) * 2.4);
        let s = slot(62u);
        return vec4<f32>(s.x + (want - s.x) * (1.0 - exp(-state.dt * 9.0)), 0.0, 0.0, 0.0);
    }
    return vec4<f32>(0.0);
}
const REST: f32 = 0.62;      // the height that leaves a line where it is

// The bake: r = how far the form lifts a line, g = depth inside the head (0 edge .. 1), b = inside the mouth, a = on a head.
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CANVAS;
    let h = head_of(p.x);
    let sd = region_sdf(uv) * CANVAS.y;
    var z = clamp((surface_depth(uv, 0.016) - 0.52) / 0.3, 0.0, 1.2) * 0.6 + clamp(surface_relief(uv, 0.012), 0.0, 1.0) * 0.4;
    z = mix(REST, z, 0.8);
    // Bar, horns and ears lie flat, so their lines run on into the head without a step.
    let limb = (h == 0u && abs(p.x - 300.0) > 42.0) || (h == 1u && p.y < 268.0 && abs(p.x - 676.0) > 54.0) || (h == 2u && p.y < 229.0);
    if (limb) { z = REST; }
    // A nose for each: the real ones are too shallow for the lines to notice.
    if (h == 0u) { z += 0.42 * exp(-pow((p.x - 298.0) / 14.0, 2.0)) * smoothstep(300.0, 385.0, p.y) * (1.0 - smoothstep(386.0, 404.0, p.y)); }
    if (h == 1u) { z += 0.50 * exp(-pow((p.x - 681.0) / 17.0, 2.0)) * smoothstep(320.0, 415.0, p.y) * (1.0 - smoothstep(418.0, 446.0, p.y)); }
    if (h == 2u) { z += 0.35 * exp(-pow(length(p - vec2<f32>(1056.0, 304.0)) / 14.0, 2.0)); }
    let m = mouth_of(h);
    let inside = 1.0 - smoothstep(0.80, 0.98, length((p - m.xy) / m.zw));
    z = mix(z, REST, inside);
    // Everything settles at the outline: no line tears off the head's edge.
    let deep = smoothstep(1.0, 20.0, sd);
    return vec4<f32>(mix(REST, z, deep), deep, inside, step(0.4, sd));
}

fn ring(d: f32, w: f32) -> f32 { return 1.0 - smoothstep(w - 0.5, w + 0.7, abs(d)); }

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let h = head_of(p.x);
    let fh = f32(h);
    let k = slot(63u);
    // A swell, not a jump: 70 ms up, then gone.
    let kick = (k.x / 0.07) * exp(1.0 - k.x / 0.07) * f_param(8u);
    let t = i_param(7u);
    let c = select(select(vec2<f32>(1057.0, 310.0), vec2<f32>(684.0, 330.0), h == 1u), vec2<f32>(298.0, 335.0), h == 0u);

    // Now and then one set loses its picture: the raster folds to a line, to a dot, and back.
    let turn = fract(t / 24.0 + fh * 0.37);
    let auto_off = f_param(4u) * smoothstep(0.90, 0.93, turn) * (1.0 - smoothstep(0.955, 0.985, turn));
    let off = max(f_param(3u), auto_off);
    let sy = 1.0 - smoothstep(0.0, 0.62, off) * 0.985;
    let sx = 1.0 - smoothstep(0.62, 1.0, off) * 0.97;
    let q0 = vec2<f32>(c.x + (p.x - c.x) / sx, c.y + (p.y - c.y) / sy);
    // The raster sways inside the head; outline, eyes and mouth hold still.
    let here = sample_prepared(q0 / CANVAS, 0.0);
    var q = q0;
    q.x -= f_param(2u) * 40.0 * sin((q0.y - c.y) / 58.0 + t * 1.6 + fh) * here.g * (1.0 - here.b);

    let gap = f_param(0u);
    let lift = f_param(1u) * 26.0 * (1.0 + kick * 0.8);
    var light = 0.0;
    let first = floor((q.y - lift * 0.7) / gap) - 1.0;
    for (var i = 0; i < 18; i++) {
        let y0 = (first + f32(i) + 0.5) * gap;
        if (y0 - q.y > lift * 0.8 + gap * 2.0) { break; }
        let a = vec2<f32>(q.x, y0) / CANVAS;
        let b0 = sample_prepared(a, 0.0);
        if (b0.a < 0.5) { continue; }
        let b1 = sample_prepared(a + vec2<f32>(1.5 / CANVAS.x, 0.0), 0.0);
        // In the open mouth the lines carry the sound, deepest in the middle.
        let wav = b0.b * sin(q.x * 0.33 + t * 7.0 + fh) * sin(q.x * 0.10 - t * 4.0) * (3.0 + 6.0 * state.audio_mid + 8.0 * kick) * min(mouth_of(h).w / 30.0, 1.0);
        let y = y0 - lift * (b0.r - REST) + wav;
        let slope = lift * (b1.r - b0.r) / 1.5;
        let d = abs(q.y - y) / sqrt(1.0 + slope * slope) * sy;
        let w = 0.85 * f_param(6u);
        light = max(light, mix(0.42, 0.75, b0.b) * (1.0 - smoothstep(w - 0.5, w + 0.6, d)));
    }
    // Mouth and eyes are drawn once, clean, on the real ones.
    let m = mouth_of(h);
    let grow = 1.0 + 0.10 * kick;
    let lip = (length((q0 - m.xy) / (m.zw * grow)) - 1.0) * min(m.z, m.w) * min(sy * 3.0, 1.0);
    light *= smoothstep(2.6, 4.2, abs(lip));
    light = max(light, ring(lip, 1.5 * f_param(6u)));
    for (var j = 0u; j < 2u; j++) {
        let e = eye_of(h, j);
        if (e.z <= 0.0) { continue; }
        let r = length(q0 - e.xy);
        if (r > e.z + 5.0) { continue; }
        let look = vec2<f32>(slot(62u).x, 0.25) * e.z * 0.34;
        light = 0.95 * (1.0 - smoothstep(e.z - 0.8, e.z + 0.6, r)) * smoothstep(0.42 * e.z - 0.8, 0.42 * e.z + 0.8, length(q0 - e.xy - look));
    }
    light *= 1.0 + 1.5 * smoothstep(0.3, 0.6, off);
    // The last thing left on the tube: one round dot.
    let rest = smoothstep(0.70, 0.95, off);
    let dd = length(p - c);
    light = light * (1.0 - rest) + rest * (1.0 - smoothstep(4.0, 6.0, dd) + 0.25 * exp(-dd * 0.14)) * 1.5;
    let ph = f_param(5u);
    var tint = mix(vec3<f32>(0.86, 0.95, 1.0), vec3<f32>(1.0, 0.44, 0.03), clamp(ph, 0.0, 1.0));
    tint = mix(tint, vec3<f32>(0.10, 1.0, 0.22), clamp(ph - 1.0, 0.0, 1.0));
    var col = tint * light * (1.25 + 0.4 * kick) + vec3<f32>(1.0) * max(light - 0.8, 0.0) * 0.8;
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(9u), uv, 10u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
