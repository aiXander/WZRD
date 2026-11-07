// regionStutter — a clip effect with memory: a stutter edit cut along the building. Each
// region of the facade (read from the show's region map, so it works on a full-frame
// layer too) freezes on its own on the sequencer's steps: a frozen region holds the frame
// it had when the step began, slid off by a step-random offset with an RGB split and a
// bright rim, while the rest of the wall plays live. Ratchets at the end of every bar
// stutter faster; kicks freeze more regions. Frozen frames fade at `decay`.
//
// Dials (f_param): 0 rate, 1 roll, 2 freeze, 3 offset, 4 split, 5 rim, 6 decay, 7 burst,
// 8 gain, 9–11 trio. Colours: 0 rim.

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
fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}
// The sequencer clock: (step index, seconds since the step began, steps per second).
// `rate` steps per beat, ratcheting ×2 then ×4 over the bar's last quarter / eighth (roll).
fn seq_clock(rate: f32, roll: f32) -> vec3<f32> {
    let bps = max(state.bpm, 1.0) / 60.0;
    let beats = state.time * bps;
    let bp = fract(beats / 4.0);
    var r = max(rate, 0.0625);
    if (roll > 0.0) {
        if (bp > 1.0 - 0.25 * roll) { r *= 2.0; }
        if (bp > 1.0 - 0.125 * roll) { r *= 2.0; }
    }
    let s = beats * r;
    return vec3<f32>(floor(s), fract(s) / (r * bps), r * bps);
}
fn finish(c: vec3<f32>, mask: f32, gain: f32) -> vec4<f32> {
    let col = max((vec3<f32>(1.0) - exp(-c * 1.5)) * mask * gain, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}

fn fx_in(uv: vec2<f32>) -> vec4<f32> { return sample_image(uv); }
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
fn clamp_box(uv: vec2<f32>) -> vec2<f32> { return clamp(uv, box_lo(), box_hi()); }
fn finish_clip(c: vec3<f32>, mask: f32, gain: f32) -> vec4<f32> {
    let col = max(c * mask * gain, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}


fn decay_factor(d: f32) -> f32 { return select(pow(clamp(d, 0.0, 1.0), 4.0 * state.dt), 0.0, d <= 0.0); }
// This pixel's region, from the regions map (independent of which pass draws it).
fn region_id(uv: vec2<f32>) -> u32 {
    let c = conditioning(MAP_REGIONS_COLOR, uv, 0.0).rgb;
    let q = vec3<u32>(round(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * 15.0));
    return q.x * 256u + q.y * 16u + q.z;
}
// x: frozen (0/1), yz: the step's random offset, w: the step's age in seconds
fn freeze_state(uv: vec2<f32>) -> vec4<f32> {
    let clk = seq_clock(f_param(0u), clamp(f_param(1u), 0.0, 1.0));
    let epoch = u32(max(clk.x, 0.0)) % 65536u;
    let h = h3(region_id(uv), epoch, 7u);
    let kick = min(state.onset_low * max(f_param(7u), 0.0), 1.5);
    let frozen = select(0.0, 1.0, h.x < clamp(f_param(2u) + 0.3 * kick, 0.0, 0.95));
    return vec4<f32>(frozen, h.y - 0.5, h.z - 0.5, clk.y);
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    let fs = freeze_state(uv);
    if (fs.x < 0.5 || fs.w < state.dt * 1.5) { return fx_in(uv); }   // live: keep capturing
    return sample_feedback(uv) * decay_factor(f_param(6u));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let offset = clamp(f_param(3u), 0.0, 1.0);
    let split = clamp(f_param(4u), 0.0, 1.0);
    let rim = max(f_param(5u), 0.0);
    let gain = f_param(8u);
    let sm_mode = u32(f_param(10u) + 0.5);
    let sm_amt = clamp(f_param(11u), 0.0, 1.0);

    let fs = freeze_state(uv);
    var c = vec3<f32>(0.0);
    if (fs.x < 0.5) {
        if (!in_box(uv)) { return vec4<f32>(0.0); }
        c = fx_in(uv).rgb;
    } else {
        let res = state.resolution.xy;
        let d = fs.yz * offset * 0.08 * vec2<f32>(res.y / res.x, 1.0);
        let sp = vec2<f32>(split * 0.01 * res.y / res.x, 0.0);
        let g = sample_feedback(uv - d).g;
        let r = sample_feedback(uv - d + sp).r;
        let b = sample_feedback(uv - d - sp).b;
        c = vec3<f32>(r, g, b);
        // Rim: where this pixel's region meets another (a 3-px probe of the region map).
        let px = 3.0 / res;
        let me = region_id(uv);
        let edge = select(0.0, 1.0, region_id(uv + vec2<f32>(px.x, 0.0)) != me || region_id(uv + vec2<f32>(0.0, px.y)) != me);
        let rc = c_param(0u).rgb * c_param(0u).rgb;
        c += rc * edge * rim * exp(-fs.w * 3.0);
    }
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { c *= mix(1.0, fm, sm_amt); } else { c *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish_clip(c, mask, gain);
}
