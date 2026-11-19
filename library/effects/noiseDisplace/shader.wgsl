// noiseDisplace — the clip pushed around by drifting smooth noise, or by itself.
// Library clip effect (gig F1, Resolume's Displace). Audio: drive `amount`.
//
// `source` Clip: each pixel reads the clip `amount` × its own brightness away along
// `angle`, so black stays put and bright parts slide (Resolume's Displace). The
// brightness is a 4-tap mean 3 px around the pixel: one raw tap makes a generated
// clip's boil tear the picture frame by frame.
//
// `source` Wall: the same push, by the wall instead: the map picked in the Surface
// trio (`map`), read as one 0..1 field at a soft blur (one 4-tap read). The picker
// feeds this source at any `map_amount`; the trio's own modes still act on top.
//
// `source` Noise (the default, unchanged): two decorrelated value-noise fields (x, y) over aspect-correct canvas
// space, scrolling in time. Displaced reads are clamped into the clip box
// (no black seams at the box edge); pixels outside the box stay dark.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the
// wall's map; Amount scales the wobble by the map (× 0 on black … × 3 on white),
// so only the wall's pale stone, lines or region centres turn liquid and the
// rest holds still.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }

fn in_box(uv: vec2<f32>) -> bool {
    return all(uv >= box_lo()) && all(uv <= box_hi());
}

fn clamp_box(uv: vec2<f32>) -> vec2<f32> {
    return clamp(uv, box_lo(), box_hi());
}

fn hash3(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + 31.32);
    return fract((q.x + q.y) * q.z);
}

// Trilinear value noise in [-1, 1].
fn vnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash3(i);
    let n100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let z0 = mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y);
    let z1 = mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y);
    return mix(z0, z1, u.z) * 2.0 - 1.0;
}

// The clip pushed by the noise at `uv`, the push × `k`, times `mask` × `g`.
fn displaced(uv: vec2<f32>, k: f32, mask: f32, g: f32) -> vec4<f32> {
    let source = round(f_param(3u));
    if (source > 1.5) {
        return pushed(uv, map_field(uv, 0.004), k, mask, g);
    }
    if (source > 0.5) {
        return pushed(uv, self_lum(uv), k, mask, g);
    }
    let amount = f_param(0u) * k;   // uv units of canvas height
    let scale = f_param(1u);    // noise cells per canvas height

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    // `speed` (cells per second) is integrated: riding it bends the drift, never jumps it.
    let p = vec3<f32>(uv * vec2<f32>(aspect, 1.0) * scale, i_param(2u) + region_seed() * 17.0);
    let d = vec2<f32>(vnoise(p), vnoise(p + vec3<f32>(41.7, 13.3, 7.1)));
    let o = d * amount * vec2<f32>(1.0 / aspect, 1.0);
    return fx_in(clamp_box(uv + o)) * (mask * g);
}

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

// Perceptual brightness of the clip at `uv` (0 on black).
fn lum(uv: vec2<f32>) -> f32 {
    return sqrt(max(dot(fx_in(clamp_box(uv)).rgb, LUMA), 0.0));
}

// The clip pushed `amount` × `l` along `angle`, the push × `k`, times `mask` × `g`.
fn pushed(uv: vec2<f32>, l: f32, k: f32, mask: f32, g: f32) -> vec4<f32> {
    let a = f_param(4u) * 6.2831853;
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let o = vec2<f32>(cos(a) / aspect, sin(a)) * (l * f_param(0u) * k);
    return fx_in(clamp_box(uv + o)) * (mask * g);
}

// The clip's own brightness around `uv`: a 4-tap mean 3 px out.
fn self_lum(uv: vec2<f32>) -> f32 {
    let px = 3.0 / max(state.resolution.xy, vec2<f32>(1.0));
    return 0.25 * (lum(uv + vec2<f32>(px.x, 0.0)) + lum(uv - vec2<f32>(px.x, 0.0))
                 + lum(uv + vec2<f32>(0.0, px.y)) + lum(uv - vec2<f32>(0.0, px.y)));
}

fn map_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(6u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let gain = f_param(5u);
    let map_mode = round(f_param(7u));
    let map_amt = clamp(f_param(8u), 0.0, 1.0);
    if (!in_box(uv)) {
        return vec4<f32>(0.0);
    }
    if (map_amt > 0.0) {
        if (map_mode < 0.5) {
            return displaced(uv, 1.0, mask, gain * mix(1.0, map_field(uv, 0.0), map_amt));
        }
        if (map_mode < 1.5) {
            return displaced(uv, 1.0, mask, gain * smoothstep(map_amt - 0.1, map_amt, map_field(uv, 0.0)));
        }
        // Amount: read broad, so the still and the liquid parts blend without a seam.
        return displaced(uv, mix(1.0, 3.0 * map_field(uv, 0.01), map_amt), mask, gain);
    }
    return displaced(uv, 1.0, mask, gain);
}
