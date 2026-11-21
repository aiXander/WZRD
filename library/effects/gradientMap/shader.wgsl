// gradientMap — one or three inks instead of a million colours.
// Library footage effect. Audio: drive `scroll` (or `repeat`).
//
// Luma, shaped by a black point and S-curve, indexes black → shadow → mid →
// high, mixed in the encoded space the hex values are picked in. The ramp
// always starts at black so the darks stay dark. Repeat folds the luma into a
// triangle wave and scroll slides it: bands of colour crawl over the forms.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Tint slides the ramp by the map, so the inks follow the wall's shapes
// (concentric per region on `regions_distance`; with scroll they travel);
// Repeat folds the ramp up to 4× more where the map is white.

#import clip
#import color
#import maps

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

fn tri(v: f32) -> f32 {
    return 1.0 - abs(1.0 - (v - 2.0 * floor(v * 0.5)));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let blacks = f_param(0u);
    let contrast = max(f_param(1u), 0.2);
    let repeat_n = f_param(2u);
    let amount = clamp(f_param(4u), 0.0, 1.0);
    let gain = f_param(5u);
    let map_mode = u32(f_param(7u) + 0.5);
    let map_amount = clamp(f_param(8u), 0.0, 1.0);

    let c = fx_in(uv);
    let straight = max(c.rgb / max(c.a, 1e-4), vec3<f32>(0.0));
    let l = dot(sqrt(straight), LUMA);
    let x = scurve((l - blacks) / max(1.0 - blacks, 1e-3), contrast);
    // `scroll` is integrated in bars (descriptor), so riding it never jumps the bands.
    let scroll = i_param(3u);
    var t = tri(x * repeat_n + scroll) * 3.0;
    var gate = 1.0;
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(6u) + 0.5), uv, 0.0);
        gate = map_gate(map_mode, f, map_amount);
        if (map_mode == 2u) {
            t = tri(x * repeat_n + scroll + f * map_amount) * 3.0;
        } else if (map_mode == 3u) {
            t = tri(x * (repeat_n * (1.0 + 3.0 * f * map_amount)) + scroll) * 3.0;
        }
    }

    var enc = vec3<f32>(0.0);
    if (t < 1.0) { enc = c_param(0u).rgb * t; }
    else if (t < 2.0) { enc = mix(c_param(0u).rgb, c_param(1u).rgb, t - 1.0); }
    else { enc = mix(c_param(1u).rgb, c_param(2u).rgb, t - 2.0); }
    // Scrolled bands would otherwise light what the clip leaves black.
    let lit = enc * enc * smoothstep(0.0, 0.1, x);
    return vec4<f32>(mix(straight, lit, amount) * c.a, c.a) * (mask * gain * gate);
}
