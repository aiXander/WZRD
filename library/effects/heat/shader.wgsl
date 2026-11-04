// heat — thermal-camera false colour from the clip's brightness.
// Library clip effect (gig F1, Resolume's Heat). Audio: drive `offset`.
//
// Luma (gamma-encoded) → black · indigo · magenta · orange · yellow ·
// white. `offset` and `cycle` scroll the palette; the result is scaled by
// a ramp on the source luma so dark stays dark whatever the palette does.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Tint pushes the palette hotter where the map is white (a full turn at 1);
// Wall swaps the clip's brightness for the map's, so the clip's light shows
// a thermal image of the wall itself (on `surface_soft`).

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

fn palette(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0) * 5.0;
    let k0 = vec3<f32>(0.0, 0.0, 0.0);
    let k1 = vec3<f32>(0.06, 0.0, 0.35);
    let k2 = vec3<f32>(0.6, 0.0, 0.55);
    let k3 = vec3<f32>(1.0, 0.25, 0.05);
    let k4 = vec3<f32>(1.0, 0.85, 0.1);
    let k5 = vec3<f32>(1.0, 1.0, 1.0);
    if (x < 1.0) { return mix(k0, k1, x); }
    if (x < 2.0) { return mix(k1, k2, x - 1.0); }
    if (x < 3.0) { return mix(k2, k3, x - 2.0); }
    if (x < 4.0) { return mix(k3, k4, x - 3.0); }
    return mix(k4, k5, x - 4.0);
}

// Mask and Reveal, the shared map modes; 1 for this effect's own modes.
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let contrast = f_param(0u);
    let offset = f_param(1u);
    let amount = clamp(f_param(3u), 0.0, 1.0);
    let gain = f_param(4u);
    let map_mode = u32(f_param(6u) + 0.5);
    let map_amount = clamp(f_param(7u), 0.0, 1.0);

    let c = fx_in(uv);
    let straight = c.rgb / max(c.a, 1e-4);
    let l = sqrt(max(dot(straight, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
    // `cycle` (palette turns per bar) is integrated in bars, so riding it never jumps.
    let scroll = i_param(2u);
    // Mirrored repeat (0→1→0 over 2) scrolls with no hard wrap seam and is
    // the identity on [0, 1], so offset 0 / cycle 0 is the plain ramp.
    let t = (l - 0.5) * contrast + 0.5 + offset + scroll;
    var pt = 1.0 - abs(fract(t * 0.5) * 2.0 - 1.0);
    var gate = 1.0;
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(5u) + 0.5), uv, 0.0);
        gate = map_gate(map_mode, f, map_amount);
        if (map_mode >= 2u) {
            // Tint: hotter by up to a full turn. Wall: the map's brightness for the clip's.
            var t2 = t + f * map_amount;
            if (map_mode == 3u) {
                t2 = mix(t, (f - 0.5) * contrast + 0.5 + offset + scroll, map_amount);
            }
            pt = 1.0 - abs(fract(t2 * 0.5) * 2.0 - 1.0);
        }
    }
    let hot = palette(pt);
    let lit = smoothstep(0.02, 0.2, l);
    let rgb = mix(straight, hot * lit, amount) * c.a;
    let out = vec4<f32>(rgb, c.a) * (mask * gain * gate);
    return out;
}
