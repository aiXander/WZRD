// clipShatter — a clip effect: the clip shatters like glass along the wall's outlines.
// Near the outlines (Source map, region outlines by default) the clip is cut into shards;
// shards break loose on their own staggered beat and on every kick, each flying off by its
// own vector while its R, G and B copies fly different distances, and the cracks between
// loose shards glow. Away from the outlines the clip plays as it is (rest).
//
// Dials (f_param): 0 shard, 1 reach, 2 spread, 3 split, 4 idle, 5 rate, 6 cracks, 7 rest,
// 8 burst, 9 source (map), 10 gain, 11–13 trio. Colours: 0 crack.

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
    let shard = max(f_param(0u), 0.005);
    let reach = max(f_param(1u), 0.002);
    let spread = clamp(f_param(2u), 0.0, 1.0);
    let split = clamp(f_param(3u), 0.0, 1.0);
    let idle = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.125);
    let cracks = max(f_param(6u), 0.0);
    let rest = clamp(f_param(7u), 0.0, 1.0);
    let burst = max(f_param(8u), 0.0);
    let gain = f_param(10u);
    let sm_mode = u32(f_param(12u) + 0.5);
    let sm_amt = clamp(f_param(13u), 0.0, 1.0);

    let res = state.resolution.xy;
    let aspect = res.x / max(res.y, 1.0);
    let bps = max(state.bpm, 1.0) / 60.0;
    let p = vec2<f32>(uv.x * aspect, uv.y) / shard;
    let n = floor(p);
    let f = p - n;
    var f1 = 8.0; var f2 = 8.0;
    var cid = vec2<f32>(0.0); var cpos = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let g = vec2<f32>(f32(i), f32(j));
            let o = h3(cell_u(n.x + g.x), cell_u(n.y + g.y), 3u).xy;
            let r = g + o - f;
            let d = dot(r, r);
            if (d < f1) { f2 = f1; f1 = d; cid = n + g; cpos = n + g + o; }
            else if (d < f2) { f2 = d; }
        }
    }
    let hc = h3(cell_u(cid.x), cell_u(cid.y), 7u);
    let centre_uv = vec2<f32>(cpos.x * shard / aspect, cpos.y * shard);
    let near = conditioning_field(u32(f_param(9u) + 0.5), centre_uv, reach);
    let loose_ok = smoothstep(0.01, 0.08, near);

    let ph = state.time * bps * rate + hc.z * 7.0;
    let e = floor(ph);
    let he = h3(cell_u(cid.x), cell_u(cid.y), u32(max(e, 0.0)) % 65536u + 11u);
    let since = fract(ph) / (rate * bps);
    var amt = select(0.0, exp(-since * 5.0), he.x < idle * 0.5);
    let kick = min(state.onset_low * burst, 1.5) * (0.4 + 0.6 * hc.y);
    amt = loose_ok * max(amt, kick);

    var c = fx_in(uv).rgb * mix(rest, 1.0, loose_ok);
    if (amt > 0.002) {
        let ang = he.y * 6.2832;
        let disp = vec2<f32>(cos(ang) / aspect, sin(ang)) * spread * 0.09 * amt;
        let k = 1.0 + 1.2 * split;
        let g = fx_in(clamp_box(uv - disp)).g;
        let r = fx_in(clamp_box(uv - disp * k)).r;
        let b = fx_in(clamp_box(uv - disp / k)).b;
        c = vec3<f32>(r, g, b) * (1.0 + 0.4 * amt);
        let edge = sqrt(f2) - sqrt(f1);
        let crack = (1.0 - smoothstep(0.0, 0.06, edge)) * amt * cracks;
        let cc = c_param(0u).rgb * c_param(0u).rgb;
        c += cc * crack * smoothstep(0.02, 0.25, lum(c));   // cracks only through the clip
    }
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(11u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { c *= mix(1.0, fm, sm_amt); } else { c *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish_clip(c, mask, gain);
}
