// scanBloom — a generator: CRT scanlines that fill the wall in a growth order. A front
// runs through the chosen growth field (the show's curated orders by default: outlines
// relay from the clock), and a band of broken scanlines trails it: rows of data dashes
// that jitter sideways on the beat, brightest just behind the front and sinking to a
// faint residue. Kicks re-light everything the front has reached as a scanline burst.
// The front is a white-hot band with an RGB fringe; after a hold a second, hot-red front
// wipes the residue away in the same order.
//
// Dials (f_param): 0 field (a map), 1 speed (∫ bars), 2 hold, 3 pitch, 4 jitter,
// 5 dash, 6 front, 7 fringe, 8 burst, 9 drive, 10 fill, 11 gain, 12–14 the trio.
// Colours: 0 ink, 1 front, 2 fringe_a, 3 fringe_b.
//
// Flash safety: rows re-jitter at most 8×/s and only shift thin dashes sideways; the
// kick burst lights dashed rows (well under half the grown area) and follows the kick.

const MAX_JOLTS_PER_S: f32 = 8.0;

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn h3(a: u32, b: u32, c: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(a, b, c))) * 2.3283064e-10;
}
fn cell_u(v: f32) -> u32 { return u32(i32(floor(v)) + 1048576); }

// 2.0 = never lit, else 0 = first … 1 = last (cookbook growth-timing).
fn growth_t(map: u32, uv: vec2<f32>) -> f32 {
    let r = conditioning_field(map, uv, 0.0);
    if (r < 0.5 / 255.0) { return 2.0; }
    return (1.0 - r) * 255.0 / 254.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let field = u32(f_param(0u) + 0.5);
    let hold = clamp(f_param(2u), 0.0, 0.4);
    let pitch = max(f_param(3u), 2.0);
    let jitter = clamp(f_param(4u), 0.0, 1.0);
    let dash = clamp(f_param(5u), 0.0, 1.0);
    let front_w = max(f_param(6u), 0.004);
    let fringe = clamp(f_param(7u), 0.0, 1.0);
    let burst = max(f_param(8u), 0.0);
    let drive = max(f_param(9u), 0.0);
    let fill = max(f_param(10u), 0.0);
    let gain = f_param(11u);
    let sm_mode = u32(f_param(13u) + 0.5);
    let sm_amt = clamp(f_param(14u), 0.0, 1.0);

    let t = growth_t(field, uv);
    if (t > 1.5) { return vec4<f32>(0.0); }

    // The cycle (∫ bars, wrapped at 1): grow, hold, wipe.
    let ph = fract(i_param(1u));
    let tg = 0.5;
    let grown = clamp(ph / tg, 0.0, 1.0) * (1.0 + 2.0 * front_w);
    let wiped = clamp((ph - tg - hold) / max(1.0 - tg - hold, 0.05), 0.0, 1.0) * (1.0 + 2.0 * front_w);
    let behind = grown - t;            // > 0 once the front has passed
    let since_wipe = wiped - t;        // > 0 once the wipe has passed

    let kick = min(state.onset_low * burst, 1.5);
    let hiss = min(state.audio_mid * drive, 1.0);
    let res = state.resolution.xy;
    let px = uv * res;
    let bps = max(state.bpm, 1.0) / 60.0;
    var r = 2.0;
    for (var k = 0; k < 4; k++) { if (r * bps > MAX_JOLTS_PER_S) { r *= 0.5; } }
    let epoch = u32(max(floor(state.time * bps * r), 0.0)) % 65536u;

    // Scanline rows: a thin line per `pitch` px, each row its own jitter and dash pattern.
    let row = floor(px.y / pitch);
    let on_row = step(fract(px.y / pitch), 0.42);
    let hr = h3(cell_u(row), epoch, 5u);
    let xj = px.x + (hr.x - 0.5) * 60.0 * (jitter + 0.6 * kick + 0.5 * hiss);
    let hr0 = h3(cell_u(row), 77u, 3u);
    let dw = 6.0 + 90.0 * hr0.x;
    let seg = h3(cell_u(xj / dw), cell_u(row), 9u + epoch % 4u);
    let dash_on = step(dash * 0.75, seg.x);
    let row_level = 0.25 + 0.75 * hr.y;

    var col = vec3<f32>(0.0);
    let ink = c_param(0u).rgb * c_param(0u).rgb;
    if (behind > 0.0 && since_wipe < 0.0) {
        let fresh = exp(-behind * 11.0);
        let lv = row_level * row_level;
        let v = on_row * dash_on * lv * fill * (fresh + 0.7 * kick);
        col += ink * v;
    }

    // The fronts: a white-hot band with an RGB fringe ahead and behind; a red wipe.
    let fw = front_w * (1.0 + 0.8 * kick);
    let fc = c_param(1u).rgb * c_param(1u).rgb;
    let fa = c_param(2u).rgb * c_param(2u).rgb;
    let fb = c_param(3u).rgb * c_param(3u).rgb;
    let rowish = 0.4 + 0.6 * on_row;
    if (ph < tg + 0.02) {
        let core = exp(-pow(behind / fw, 2.0));
        let ahead = exp(-pow((behind + fw * 1.6) / fw, 2.0));
        let after = exp(-pow((behind - fw * 1.6) / fw, 2.0));
        col += (fc * core * 1.4 + fringe * (fa * ahead + fb * after)) * rowish;
    }
    if (wiped > 0.0 && wiped < 1.0 + 2.0 * front_w) {
        let w = exp(-pow(since_wipe / fw, 2.0));
        col += fa * w * rowish * 1.2;
    }

    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    col = (vec3<f32>(1.0) - exp(-col * 1.5)) * mask * gain;
    col = max(col, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
