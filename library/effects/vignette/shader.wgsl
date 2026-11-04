// vignette — the clip fades out toward its own box edges.
// Library clip effect (gig F1, Resolume's Vignette). Audio: drive `radius`.
//
// Distance from the clip-box centre, normalised so 1 = the box edge;
// `roundness` blends a rectangular falloff (0) into an elliptical one (1).
// Softens hard region edges on fabric; with audio on `radius` the light
// breathes out from the centre.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Shape swaps the box distance for 1 − map², so the fade follows the wall:
// on `regions_distance` every region gets its own vignette, `radius` and
// `soft` still set where and how fast it falls off (and audio still breathes).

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
    let radius = f_param(0u);
    let soft = max(f_param(1u), 1e-3);
    let roundness = clamp(f_param(2u), 0.0, 1.0);
    let gain = f_param(3u);
    let map_mode = u32(f_param(5u) + 0.5);
    let map_amount = clamp(f_param(6u), 0.0, 1.0);

    // min/max of the corners: a flipped clip's box has its min edge past its max (the
    // fade is symmetric, so it needs no mirroring).
    let b = layer.image_box;
    let lo = min(b.xy, b.zw);
    let size = max(max(b.xy, b.zw) - lo, vec2<f32>(1e-6));
    let p = abs((uv - lo) / size - 0.5) * 2.0;
    let d = mix(max(p.x, p.y), length(p), roundness);
    var fade = 1.0 - smoothstep(radius - soft, radius, d);
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(4u) + 0.5), uv, 0.0);
        if (map_mode == 2u) {
            // 1 − map² so the fade spans more than a rim (`regions_distance` is sqrt(inset)).
            let d2 = mix(mix(max(p.x, p.y), length(p), roundness), 1.0 - f * f, map_amount);
            fade = 1.0 - smoothstep(radius - soft, radius, d2);
        }
        fade *= map_gate(map_mode, f, map_amount);
    }
    return fx_in(uv) * (fade * mask * gain);
}
