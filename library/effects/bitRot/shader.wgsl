// bitRot — a generator: domain-warped noise crushed to 1 bit. Organic blobs, zebra bands
// or a crust of grains, their soft edges turned into an ordered-dither stipple on chunky
// pixels; optionally stuttered to a few frames per beat, slipped on the beat, torn into
// sliding bands. Slime, static and corrupted texture in one dial set.
//
// Dials (f_param): 0 scale, 1 threshold, 2 dither, 3 crush, 4 warp, 5 speed (∫), 6 mode,
// 7 bands, 8 stutter, 9 tear, 10 slip, 11 kick, 12 rim, 13 frame, 14 variant, 15 gain,
// 16–18 the surface-map trio. Colours: 0 ink, 1 rim.
//
// Flash safety: slips are capped at 5 per second on the beat grid (the strobeGate rule);
// a kick only nudges the threshold, so blobs swell a little rather than flash.

const MAX_STEPS_PER_S: f32 = 5.0;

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
fn h1(a: u32, b: u32, c: u32) -> f32 {
    return f32(pcg3d(vec3<u32>(a, b, c)).x) * 2.3283064e-10;
}
fn cell_u(v: f32) -> u32 {
    return u32(i32(floor(v)) + 1048576);
}
fn vnoise(p: vec2<f32>, salt: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let x0 = cell_u(i.x);
    let x1 = cell_u(i.x + 1.0);
    let y0 = cell_u(i.y);
    let y1 = cell_u(i.y + 1.0);
    let a = h1(x0, y0, salt);
    let b = h1(x1, y0, salt);
    let c = h1(x0, y1, salt);
    let d = h1(x1, y1, salt);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn fbm3(p0: vec2<f32>, salt: u32) -> f32 {
    var p = p0;
    var s = 0.0;
    var amp = 0.5;
    for (var o = 0u; o < 3u; o++) {
        s += amp * vnoise(p, salt + o * 101u);
        p = vec2<f32>(p.x * 1.6 - p.y * 1.2, p.x * 1.2 + p.y * 1.6) * 1.01;   // ×2.01, turned
        amp *= 0.5;
    }
    return s / 0.875;
}
fn b2(x: u32, y: u32) -> u32 {
    return ((x ^ y) & 1u) * 2u + (y & 1u);
}
fn bayer8(c: vec2<u32>) -> f32 {
    let v = 16u * b2(c.x, c.y) + 4u * b2(c.x >> 1u, c.y >> 1u) + b2(c.x >> 2u, c.y >> 2u);
    return (f32(v) + 0.5) / 64.0;
}

// ── The surface-map trio: f_param 16 map, 17 mode, 18 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_DRIVE: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(16u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let scale = max(f_param(0u), 0.01);
    var thr = clamp(f_param(1u), 0.0, 1.0);
    let dither = clamp(f_param(2u), 0.0, 1.0);
    let crush = max(f_param(3u), 1.0);
    let warp = max(f_param(4u), 0.0);
    let speed = f_param(5u);
    let mode = u32(clamp(f_param(6u), 0.0, 2.0) + 0.5);
    let bands = max(f_param(7u), 1.0);
    let stutter = max(f_param(8u), 0.0);
    let tear = clamp(f_param(9u), 0.0, 1.0);
    let slip = clamp(f_param(10u), 0.0, 1.0);
    let kick = max(f_param(11u), 0.0);
    let rim = clamp(f_param(12u), 0.0, 1.0);
    let canvas_frame = f_param(13u) > 0.5;
    let variant = u32(max(f_param(14u), 0.0) + 0.5);
    let gain = f_param(15u);
    let sm_mode = u32(f_param(17u) + 0.5);
    let sm_amt = clamp(f_param(18u), 0.0, 1.0);

    var centre = region_centroid();
    var bb = region_bbox();
    var salt = u32(region_seed() * 65536.0) * 7u + variant * 7919u + 61u;
    if (canvas_frame) {
        centre = vec2<f32>(0.5);
        bb = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        salt = variant * 7919u + 61u;
    }
    let res = state.resolution.xy;
    let bw = max((bb.z - bb.x) * res.x, 8.0);
    var px = uv * res;

    let bps = max(state.bpm, 1.0) / 60.0;
    let beats = state.time * bps;

    // Tear: horizontal bands slip sideways, re-rolled 12× a second.
    let kick_t = min(state.onset_low * kick, 1.5);
    if (tear > 0.0) {
        let te = u32(floor((state.time * 12.0) % 65536.0));
        let bh = 4.0 + 28.0 * h1(cell_u(px.y / 40.0), te, salt + 5u);
        let tr = h3(cell_u(px.y / bh), te, salt + 7u);
        if (tr.x < 0.09 * tear) {
            px.x += (tr.y - 0.5) * bw * 0.4 * tear;
        }
    }

    // Crush: everything below is computed once per big pixel.
    let cell = floor(px / crush);
    let pc = (cell + 0.5) * crush;
    let aspect = res.x / max(res.y, 1.0);
    let p = (pc / res - centre) * vec2<f32>(aspect, 1.0) / scale;

    // Motion: the integrated phase, optionally held to a few steps per beat (stutter).
    var anim = i_param(5u);
    if (stutter > 0.0) {
        let since = fract(beats * stutter) / stutter / bps;   // seconds since this step began
        anim -= speed * since;
    }
    // Slip: on each (capped) beat the field jumps to a new spot.
    var rate = 1.0;
    for (var k = 0; k < 4; k++) {
        if (rate * bps > MAX_STEPS_PER_S) { rate *= 0.5; }
    }
    let beat_n = u32(max(floor(beats * rate), 0.0));
    let sr = h3(beat_n, salt, 9u);
    let off = (sr.xy - 0.5) * slip * 6.0;

    let q = vec2<f32>(vnoise(p * 0.7 + vec2<f32>(anim * 0.3, 1.7) + off, salt + 1u),
                      vnoise(p * 0.7 + vec2<f32>(5.2, -anim * 0.25) + off, salt + 2u)) - 0.5;
    var f = fbm3(p + off + warp * 2.0 * q + vec2<f32>(0.0, anim * 0.2), salt + 3u);
    f = clamp((f - 0.5) * 2.4 + 0.5, 0.0, 1.0);

    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        sm_f = sm_field(uv, select(0.004, 0.02, sm_mode == M_DRIVE));
        if (sm_mode == M_DRIVE) { thr = mix(thr, 1.0 - sm_f, sm_amt); }
    }
    thr -= 0.06 * kick_t;

    let bay = bayer8(vec2<u32>(vec2<i32>(cell) & vec2<i32>(7)));
    let dz = f - thr;
    var v = 0.0;
    if (mode == 0u) {
        // Fill: 1 bit, the soft edge stippled by ordered dither.
        v = step(0.0, dz + (bay - 0.5) * dither);
    } else if (mode == 1u) {
        // Bands: zebra contours of the field, dithered at their edges.
        let g = fract(f * bands + (bay - 0.5) * dither);
        v = step(g, 1.0 - thr);
    } else {
        // Crust: only the edge zone, as a sparse dither of grains.
        let w = max(dither, 0.02) * 0.5;
        let a = 1.0 - abs(dz) / w;
        v = step(bay, a * 0.8);
    }
    // Rim: the pixels near the edge take the rim colour.
    let near = 1.0 - smoothstep(0.0, max(dither, 0.02) * 0.6, abs(dz));
    let ink = c_param(0u).rgb * c_param(0u).rgb;
    let rc = c_param(1u).rgb * c_param(1u).rgb;
    var col = mix(ink, rc, rim * near) * v;
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
