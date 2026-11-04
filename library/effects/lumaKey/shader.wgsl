// lumaKey — keep only the clip's bright parts (or only its dark parts).
// Library clip effect (gig F1). Audio: drive `threshold`.
//
// Keys on gamma-encoded luma of the straight colour with a soft ramp.
// Keyed-out pixels are zero light, so this also kills a clip's lifted
// dark floor (the haze check_frames warns about). `invert` = 1 keeps the
// dark parts instead.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Threshold lets the map set the key locally (white opens it, black closes
// it), so the clip breaks through on the wall's features first.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// Mask and Reveal, the shared map modes; 1 for this effect's own modes.
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    var threshold = f_param(0u);
    let soft = max(f_param(1u), 1e-3);
    let invert = f_param(2u) > 0.5;
    let gain = f_param(3u);
    let map_mode = u32(f_param(5u) + 0.5);
    let map_amount = clamp(f_param(6u), 0.0, 1.0);

    var gate = 1.0;
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(4u) + 0.5), uv, 0.0);
        gate = map_gate(map_mode, f, map_amount);
        if (map_mode == 2u) {
            // At 1 the key sits at 1 − map (minus `soft`, so white keeps the whole clip).
            threshold = mix(threshold, 1.0 - f - soft * f, map_amount);
        }
    }

    let c = fx_in(uv);
    let straight = c.rgb / max(c.a, 1e-4);
    let l = sqrt(max(dot(straight, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
    var key = smoothstep(threshold, threshold + soft, l);
    if (invert) {
        key = 1.0 - key;
    }
    return c * (key * mask * gain * gate);
}
