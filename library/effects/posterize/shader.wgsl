// posterize — quantize the clip's colour into a few flat bands.
// Library clip effect (gig F1). Audio: drive `levels` (fewer on a hit).
//
// Quantizes straight (un-premultiplied) colour in a gamma-encoded space so
// the bands are perceptually even, then re-premultiplies. Black stays
// black: band 0 of every channel is zero light.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Levels makes the bands bolder (toward 2) where the map is white; Shift
// slides the band edges by the map, so the band contours bend round the
// wall's shapes (concentric inside each region on `regions_distance`).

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
    let levels = max(round(f_param(0u)), 2.0);
    let gamma = max(f_param(1u), 0.05);
    let amount = clamp(f_param(2u), 0.0, 1.0);
    let gain = f_param(3u);
    let map_mode = u32(f_param(5u) + 0.5);
    let map_amount = clamp(f_param(6u), 0.0, 1.0);

    let c = fx_in(uv);
    let straight = c.rgb / max(c.a, 1e-4);
    let enc = pow(clamp(straight, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / (2.2 * gamma)));
    var steps = levels - 1.0;
    var q = floor(enc * steps + 0.5) / steps;
    var gate = 1.0;
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(4u) + 0.5), uv, 0.0);
        gate = map_gate(map_mode, f, map_amount);
        if (map_mode == 2u) {
            steps = max(round(mix(levels, 2.0, f * map_amount)), 2.0) - 1.0;
            q = floor(enc * steps + 0.5) / steps;
        } else if (map_mode == 3u) {
            // The band lattice slid by s, the top clamped at 1. The lowest band fades
            // in from black over its first half, so black stays zero light.
            let s = f * map_amount;
            let k = floor(enc * steps + 0.5 - s);
            q = min(max(k + s, vec3<f32>(0.0)) / steps, vec3<f32>(1.0)) * min(enc * steps * 2.0, vec3<f32>(1.0));
        }
    }
    let lin = pow(q, vec3<f32>(2.2 * gamma));
    let rgb = mix(straight, lin, amount) * c.a;
    return vec4<f32>(rgb, c.a) * (mask * gain * gate);
}
