// coj_gallery: Canned audience: two rows of round heads sit in the curtain, only their eyes lit, until a laugh runs along the rows; one gets it far too late, one sleeps through everything.
// Floats: 0 every, 1 laugh, 2 heads, 3 look, 4 kick, 5 gain, 6 map, 7 map_mode, 8 map_amount.
#import maps
#import hash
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

fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i == 0u) {                                   // the laugh: (seconds since it broke out, count, clock)
        let s = slot(0u);
        if (slots_age() == 0u) { return vec4<f32>(9.0, 0.0, 0.0, 0.0); }
        let k = slot(63u);
        let every = max(f_param(0u), 0.5);
        let due = s.z > every;
        return vec4<f32>(select(s.x + state.dt, 0.0, due), s.y + select(0.0, 1.0, due), select(s.z + state.dt, 0.0, due), 0.0);
    }
    return vec4<f32>(0.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let t = state.time;
    let laugh = slot(0u);
    let k = slot(63u);
    let hop = exp(-k.x * 7.0) * f_param(4u);
    // The valance sags like the ceiling line: two rows of seats follow it.
    let c = (p.x - 690.0) / 690.0;
    let top = 83.0 - 36.0 * c * c;
    let R = f_param(2u);
    let pitch = R * 2.35;
    var col = vec3<f32>(0.0);
    let rows = i32(clamp(floor(150.0 / (R * 1.9)), 1.0, 4.0));
    for (var r = 0; r < rows; r++) {                 // back row first, the front row covers it
        let fr = f32(r);
        let n = floor(p.x / pitch - 0.5 * f32(r % 2)) ;
        let cell = n + 0.5 + 0.5 * f32(r % 2);
        let id = hash22(vec2<f32>(n + 40.0, fr + 7.0));
        let id2 = hash22(vec2<f32>(n + 90.0, fr + 31.0));
        let sleeper = r == rows - 1 && i32(n) == i32(floor(905.0 / pitch));
        let late = r == 0 && i32(n) == i32(floor(330.0 / pitch));

        // The laugh breaks out on the left and runs along the rows; one gets it far too late.
        let u = cell * pitch / 1376.0;
        let side_u = select(u, 1.0 - u, u32(laugh.y) % 2u == 0u);
        var since = laugh.x - side_u * 0.9 - id.x * 0.22;
        if (late) { since = laugh.x - 3.0; }
        let life = 1.5 + id.y * 0.8;
        var open = smoothstep(0.0, 0.12, since) * (1.0 - smoothstep(life, life + 0.35, since));
        open = max(open, f_param(1u) * smoothstep(id.x * 0.7, id.x * 0.7 + 0.3, f_param(1u)));
        if (sleeper) { open = 0.0; }
        let shake = open * sin(t * 23.0 + id.x * 40.0);

        let seat = vec2<f32>(cell * pitch, top + R * 1.02 + fr * R * 1.72);
        var q = p - seat;
        q.y -= shake * 2.2 - hop * 7.0 * step(0.0, 0.5 - f32(sleeper)) + (1.0 - open) * 0.8 * sin(t * 1.3 + id.y * 9.0);
        let tilt = (id.y - 0.5) * 0.35 + shake * 0.05 + select(0.0, 0.42, sleeper);
        q = vec2<f32>(q.x * cos(tilt) + q.y * sin(tilt), -q.x * sin(tilt) + q.y * cos(tilt)) / R;
        q.y += open * 0.10;                          // thrown back
        let aa = 1.2 / R;
        let egg = length(q * vec2<f32>(0.98 + 0.28 * id2.x, 1.10 - 0.16 * id2.x)) - 1.0;
        let face = 1.0 - smoothstep(-aa, aa, egg);
        let hue = u32(id2.y * 5.0);
        // Pale faces read best on the print; hair, crown or cap gives each one its colour.
        let dye = select(select(select(select(vec3<f32>(0.05, 0.25, 1.0), vec3<f32>(1.0, 0.06, 0.06), hue == 1u), vec3<f32>(1.0, 0.55, 0.0), hue == 2u), vec3<f32>(0.0, 0.70, 0.45), hue == 3u), vec3<f32>(1.0, 0.10, 0.50), hue == 4u);
        var skin = mix(vec3<f32>(1.0, 0.84, 0.66), vec3<f32>(1.0, 0.95, 0.86), id.x);
        let kind = u32(id2.x * 3.999);
        var brow = -0.52;
        if (kind == 0u) { brow = -0.46 + 0.10 * sin(q.x * 7.0 + id.x * 6.0); }                  // a fringe
        if (kind == 1u) { brow = -0.62 + 0.30 * abs(fract(q.x * 1.8) - 0.5) * 2.0 - 0.1; }        // a paper crown
        if (kind == 3u) { brow = -0.60 + 0.35 * q.x; }                                        // a parting
        let hair = 1.0 - smoothstep(brow - aa, brow + aa, q.y);
        skin = mix(skin, dye * mix(1.0, step(0.5, fract(q.y * 4.0)), f32(kind == 2u) * 0.8), hair);
        skin = mix(skin, dye, 1.0 - smoothstep(0.15 - aa, 0.15 + aa, length(q - vec2<f32>(0.0, 0.03))));   // the nose
        // In the dark only eyes; laughing, the whole face lights.
        var f = skin * open * 1.15;
        let ex = 0.36;
        var look = vec2<f32>(sin(floor(t * 0.45 + id.x * 0.4) * 2.1) * 0.5 * (1.0 - abs(f_param(3u))) + f_param(3u), 0.25);
        let e = vec2<f32>(abs(q.x) - ex, q.y + 0.18);
        let blink = step(0.965, fract(t * (0.17 + 0.1 * id.y) + id.x * 7.0));
        let er = 0.25;
        let white = (1.0 - smoothstep(er - aa, er + aa, length(e)));
        let eq = vec2<f32>(e.x * sign(q.x), e.y);
        let pupil = 1.0 - smoothstep(0.12 - aa, 0.12 + aa, length(eq - look * 0.11));
        let lid = 1.0 - smoothstep(0.045 - aa * 0.5, 0.045 + aa, abs(length(e + vec2<f32>(0.0, -0.10)) - 0.22) + step(0.02, e.y) );    // a happy arc
        let shut = 1.0 - smoothstep(0.05 - aa * 0.3, 0.05 + aa, max(abs(e.y - 0.04), abs(e.x) - 0.22));
        if (sleeper) { f = max(f, vec3<f32>(1.0, 0.9, 0.7) * shut * 0.75); }
        else if (open > 0.5) { f = mix(f, vec3<f32>(0.0), lid); }
        else { f = mix(f, vec3<f32>(1.15, 1.1, 0.95) * (1.0 - pupil), white * (1.0 - blink)); }
        // The mouth: a black half moon with a row of teeth.
        let mq = vec2<f32>(q.x, q.y - 0.14);
        let mr = length(mq * vec2<f32>(1.0, 1.0 / max(1.05 * open, 0.05))) - 0.56;
        let gape = (1.0 - smoothstep(-aa, aa, mr)) * smoothstep(-aa, aa, mq.y) * open;
        f = mix(f, vec3<f32>(0.0), gape);
        f = mix(f, vec3<f32>(1.2), gape * (1.0 - smoothstep(0.13 - aa, 0.13 + aa, mq.y)));
        f = mix(f, vec3<f32>(1.0, 0.08, 0.12), gape * (1.0 - smoothstep(0.2 - aa, 0.2 + aa, length(mq - vec2<f32>(0.0, 0.52 * open)))));
        // The front row blacks out the row behind, outline included.
        col = mix(col * (1.0 - smoothstep(-aa, aa, -(egg - 0.10))), f, face);
    }
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(5u), uv, 6u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
