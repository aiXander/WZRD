// hueShift — rotate the clip's hues (static offset + slow cycle) and set saturation.
// Library clip effect (gig F1, Resolume's Saturation folded in). Audio: drive `shift`.
//
// A rotation around the grey axis in YIQ — linear, so it works on
// premultiplied colour directly and black stays black. Result clamped
// back into [0, alpha].
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Tint turns the hue further by the map (up to a full turn: one colour per
// region on `regions_color`, a rainbow up the wall's shapes on the others);
// Saturate scales the saturation by 2 × map (grey where the map is black,
// twice as vivid where it is white).

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const TAU: f32 = 6.2831853;

// Mask and Reveal, the shared map modes; 1 for this effect's own modes.
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

fn rotate_hue(c: vec4<f32>, a: f32, sat: f32) -> vec4<f32> {
    let y = dot(c.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let i = dot(c.rgb, vec3<f32>(0.596, -0.274, -0.322));
    let q = dot(c.rgb, vec3<f32>(0.211, -0.523, 0.312));
    let ca = cos(a);
    let sa = sin(a);
    let i2 = (i * ca - q * sa) * sat;
    let q2 = (i * sa + q * ca) * sat;
    let rgb = vec3<f32>(
        y + 0.956 * i2 + 0.621 * q2,
        y - 0.272 * i2 - 0.647 * q2,
        y - 1.106 * i2 + 1.703 * q2,
    );
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(c.a)), c.a);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let shift = f_param(0u);    // turns
    let sat = max(f_param(2u), 0.0);
    let gain = f_param(3u);
    let map_mode = u32(f_param(5u) + 0.5);
    let map_amount = clamp(f_param(6u), 0.0, 1.0);

    let c = fx_in(uv);
    // `speed` (turns per bar) is integrated in bars, so riding it never jumps the hue.
    let a = (shift + i_param(1u)) * TAU;

    let y = dot(c.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let i = dot(c.rgb, vec3<f32>(0.596, -0.274, -0.322));
    let q = dot(c.rgb, vec3<f32>(0.211, -0.523, 0.312));
    let ca = cos(a);
    let sa = sin(a);
    let i2 = (i * ca - q * sa) * sat;
    let q2 = (i * sa + q * ca) * sat;
    let rgb = vec3<f32>(
        y + 0.956 * i2 + 0.621 * q2,
        y - 0.272 * i2 - 0.647 * q2,
        y - 1.106 * i2 + 1.703 * q2,
    );
    var out = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(c.a)), c.a) * (mask * gain);
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(4u) + 0.5), uv, 0.0);
        if (map_mode == 2u) {
            out = rotate_hue(c, a + f * map_amount * TAU, sat) * (mask * gain);
        } else if (map_mode == 3u) {
            out = rotate_hue(c, a, sat * mix(1.0, 2.0 * f, map_amount)) * (mask * gain);
        }
        out *= map_gate(map_mode, f, map_amount);
    }
    return out;
}
