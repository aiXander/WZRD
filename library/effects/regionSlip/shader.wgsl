// regionSlip — a clip effect: the clip cut into slices across each region's own box
// (rows, columns, or alternating per bar), and on every sequencer step a share of the
// slices slip sideways along themselves with an RGB split, a few drop out to black, and
// slipped slices get hard bright edges. Slips ease back over `decay`; ratchets at the end
// of every bar; kicks slip more slices. Untouched slices play the clip as it is.
//
// Dials (f_param): 0 slices, 1 orient, 2 density, 3 rate, 4 roll, 5 shift, 6 split,
// 7 gaps, 8 edges, 9 decay, 10 burst, 11 gain, 12–14 trio. Colours: 0 edge.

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


fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let slices = max(f_param(0u), 1.0);
    let orient = u32(f_param(1u) + 0.5);
    let density = clamp(f_param(2u), 0.0, 1.0);
    let rate = f_param(3u);
    let roll = clamp(f_param(4u), 0.0, 1.0);
    let shift = clamp(f_param(5u), 0.0, 1.0);
    let split = clamp(f_param(6u), 0.0, 1.0);
    let gaps = clamp(f_param(7u), 0.0, 1.0);
    let edges = max(f_param(8u), 0.0);
    let decay = max(f_param(9u), 0.01);
    let burst = max(f_param(10u), 0.0);
    let gain = f_param(11u);
    let sm_mode = u32(f_param(13u) + 0.5);
    let sm_amt = clamp(f_param(14u), 0.0, 1.0);

    let res = state.resolution.xy;
    let clk = seq_clock(rate, roll);
    let epoch = u32(max(clk.x, 0.0)) % 65536u;
    let env = exp(-clk.y / decay);
    let bar = floor(state.time * max(state.bpm, 1.0) / 240.0);
    let bb = region_bbox();
    let size = max(bb.zw - bb.xy, vec2<f32>(1e-4));
    let local = (uv - bb.xy) / size;
    var o = orient;
    if (orient == 2u) { o = u32(bar) % 2u; }
    let across = select(local.y, local.x, o == 1u);
    let span_px = select(size.y * res.y, size.x * res.x, o == 1u);
    let sidx = floor(across * slices);
    let salt = u32(region_seed() * 65536.0);
    let hs = h3(cell_u(sidx), epoch, salt + 11u);
    let kick = min(state.onset_low * burst, 1.5);
    let slipped = hs.x < clamp(density + 0.3 * kick, 0.0, 0.95);

    if (!slipped) {
        var c0 = fx_in(uv).rgb;
        if (sm_amt > 0.0) {
            let fm = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
            if (sm_mode == 0u) { c0 *= mix(1.0, fm, sm_amt); } else { c0 *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
        }
        return finish_clip(c0, mask, gain);
    }
    if (hs.z < gaps * env) { return vec4<f32>(0.0); }

    var dir = vec2<f32>(1.0, 0.0);
    if (o == 1u) { dir = vec2<f32>(0.0, 1.0); }
    let amt = (hs.y - 0.5) * shift * 0.35 * (0.25 + 0.75 * env) * (1.0 + 0.5 * kick);
    let d = dir * amt * vec2<f32>(res.y / res.x, 1.0) * select(1.0, res.x / res.y, o == 1u);
    let sp = dir * split * 0.012 * env * vec2<f32>(res.y / res.x, 1.0);
    let g = fx_in(clamp_box(uv - d)).rgb;
    let r = fx_in(clamp_box(uv - d + sp)).r;
    let b = fx_in(clamp_box(uv - d - sp)).b;
    var c = vec3<f32>(r, g.g, b);

    let f = fract(across * slices);
    let edge_px = min(f, 1.0 - f) * span_px / slices;
    let border = (1.0 - smoothstep(0.5, 2.0, edge_px)) * edges * env;
    let ec = c_param(0u).rgb * c_param(0u).rgb;
    c += ec * border * smoothstep(0.02, 0.2, lum(c));   // edges only where the clip has light
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { c *= mix(1.0, fm, sm_amt); } else { c *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish_clip(c, mask, gain);
}
