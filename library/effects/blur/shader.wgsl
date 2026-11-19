// blur — the clip blurred by a radius (Resolume's Pixel Blur).
// Library clip effect. Audio: drive `radius`.
//
// A wide blur in one pass needs dozens of clip taps per pixel. This one runs in the
// layer's memory at half resolution, four small passes a frame
// (`"memory": {"steps": 4, "scale": 0.5}`), each 9 taps over a quarter of the pixels:
//   step 0  across, tight   reads the clip (and downsamples it: a tap at a memory texel's
//                           centre is the mean of its 2×2 canvas pixels)
//   step 1  down,   tight
//   step 2  across, wide    4× the spacing: its input is already smooth, so sparse taps
//   step 3  down,   wide    don't alias
// Two passes per axis also round the kernel off (near-Gaussian, no square highlights).
// `effect()` then reads the result with one tap. About 11 taps per canvas pixel at any
// radius, against 18+ for a full-resolution separable blur a fifth as wide.
//
// `radius` is the blur's sigma in canvas heights. Under ~3 px the half-resolution
// picture is softer than asked, so the sharp clip is mixed back in toward radius 0.
// `decay` (the library's memory dial: retention per second = decay⁴) keeps last frame's
// blurred picture in step 0, so motion smears and the ghosts blur further as they fade;
// 0 = no memory of the past at all.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the wall's
// map; Focus blurs only on the map's white and keeps the clip sharp on its black.

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
fn clamp_box(uv: vec2<f32>) -> vec2<f32> { return clamp(uv, box_lo(), box_hi()); }

// Memory reads stay half a texel inside the layer's box: past it the memory is 0 and
// the blur would pull darkness in from the edge.
fn clamp_mem(uv: vec2<f32>) -> vec2<f32> {
    let h = feedback_texel() * 0.5;
    return clamp(uv, layer.layer_box.xy + h, layer.layer_box.zw - h);
}

fn decay_factor(decay: f32) -> f32 {
    let d = clamp(decay, 0.0, 1.0);
    return select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0);
}

// 9 taps, weights exp(−i² / 12.5): one pass blurs by 2.08 tap spacings (sigma).
const W = array<f32, 5>(1.0, 0.92312, 0.72615, 0.48675, 0.27804);
const W_SUM: f32 = 5.82812;
const WIDE: f32 = 4.0;
// Sigma of the four passes together, in tight-pass tap spacings: 2.08 · √(1 + WIDE²).
const SIGMA_PER_SPACING: f32 = 8.576;

// The blur's sigma in canvas pixels.
fn sigma_px() -> f32 {
    return max(f_param(0u), 0.0) * state.resolution.y;
}

// The tight passes' tap spacing, in memory texels.
fn spacing() -> f32 {
    let texel_px = feedback_texel().y * state.resolution.y;
    return sigma_px() / (SIGMA_PER_SPACING * texel_px);
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    let age = feedback_age();
    let step = age % 4u;
    let t = feedback_texel();
    let d = spacing();
    if (step == 0u) {
        var acc = fx_in(clamp_box(uv));
        if (d > 0.0) {
            acc *= W[0];
            let o = vec2<f32>(d * t.x, 0.0);
            for (var i = 1; i <= 4; i++) {
                let k = o * f32(i);
                acc += (fx_in(clamp_box(uv + k)) + fx_in(clamp_box(uv - k))) * W[i];
            }
            acc /= W_SUM;
        }
        let keep = decay_factor(f_param(1u));
        if (keep > 0.0 && age >= 4u) {
            acc = mix(acc, sample_feedback(uv), keep);
        }
        return acc;
    }
    if (d <= 0.0) {
        return sample_feedback(uv);
    }
    let reach = d * select(1.0, WIDE, step >= 2u);
    let o = select(vec2<f32>(t.x, 0.0), vec2<f32>(0.0, t.y), (step & 1u) == 1u) * reach;
    var acc = sample_feedback(uv) * W[0];
    for (var i = 1; i <= 4; i++) {
        let k = o * f32(i);
        acc += (sample_feedback(clamp_mem(uv + k)) + sample_feedback(clamp_mem(uv - k))) * W[i];
    }
    return acc / W_SUM;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) {
        return vec4<f32>(0.0);
    }
    var soft = sample_feedback(uv);
    // Toward radius 0 the sharp clip comes back (not while a smear is held: that lives
    // only in the memory).
    let sharp_mix = (1.0 - smoothstep(0.0, 3.0, sigma_px())) * (1.0 - smoothstep(0.0, 0.15, f_param(1u)));
    if (sharp_mix > 0.0) {
        soft = mix(soft, fx_in(uv), sharp_mix);
    }
    var light = mask * f_param(2u);
    let map_amt = clamp(f_param(5u), 0.0, 1.0);
    if (map_amt > 0.0) {
        let mode = u32(f_param(4u) + 0.5);
        let field = conditioning_field(u32(f_param(3u) + 0.5), uv, select(0.0, 0.006, mode == 2u));
        if (mode == 0u) {
            light *= mix(1.0, field, map_amt);
        } else if (mode == 1u) {
            light *= smoothstep(map_amt - 0.1, map_amt, field);
        } else {
            soft = mix(fx_in(uv), soft, mix(1.0, field, map_amt));
        }
    }
    return max(soft, vec4<f32>(0.0)) * light;
}
