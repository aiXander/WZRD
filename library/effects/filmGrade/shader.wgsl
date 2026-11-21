// filmGrade — the first thing to reach for on flat, plastic AI footage.
// Library footage effect. Audio: drive `halation`.
//
// Grades in a gamma-2 encoding: black point, film S-curve on luma (hue kept by
// rescaling), highlights desaturate the way film does, split tone multiplies
// so black stays zero light. Halation is the red glow film gets round bright
// sources; grain multiplies, so it never lifts the floor.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Tint lets the map pick the split tone (black → shadows colour, white →
// highlights colour, toward full `split`), so the wall's materials grade
// apart; Grain adds up to 1 of grain where the map is white (film texture
// along the wall's lines on `lineart_xdog`). Both act on the graded light as
// a factor, so the grade itself runs exactly as without the map.

#import clip
#import color
#import hash
#import maps

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

// Halation's source: only what's bright spills. `sample_image_blur` reads it blurred.
fn blur_source(uv: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(max(dot(tap(uv).rgb, LUMA) - 0.45, 0.0));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let crush = f_param(0u);
    let contrast = max(f_param(1u), 0.2);
    let saturation = f_param(2u);
    let split = clamp(f_param(3u), 0.0, 1.0);
    let halation = f_param(4u);
    let grain = f_param(5u);
    let gain = f_param(6u);
    let shadows = c_param(0u).rgb;
    let highlights = c_param(1u).rgb;
    let map_mode = u32(f_param(8u) + 0.5);
    let map_amount = clamp(f_param(9u), 0.0, 1.0);

    let c = fx_in(uv);
    let enc = sqrt(max(c.rgb / max(c.a, 1e-4), vec3<f32>(0.0)));
    let l = dot(enc, LUMA);
    let y = scurve((l - crush) / max(1.0 - crush, 1e-3), contrast);
    var col = enc * (y / max(l, 1e-3));
    col = mix(vec3<f32>(y), col, saturation * (1.0 - 0.5 * y * y * y));
    let tone = mix(shadows / max(max(shadows.r, max(shadows.g, shadows.b)), 1e-3),
                   highlights / max(max(highlights.r, max(highlights.g, highlights.b)), 1e-3),
                   smoothstep(0.15, 0.75, y));
    col *= mix(vec3<f32>(1.0), tone, split);
    var lin = col * col;

    if (halation > 0.0) {
        // The bright light within about 26 px (a disc that wide has sigma 13 px, and
        // the blur's sigma is 0.75 × its size).
        let spill = sample_image_blur(uv, 17.0 / max(state.resolution.y, 1.0)).r;
        lin += vec3<f32>(1.0, 0.28, 0.08) * spill * halation * 1.6;
    }

    if (grain > 0.0) {
        let frame = floor((state.time % 600.0) * 24.0);
        let n = hash22(floor(uv * state.resolution.xy / 2.0) + vec2<f32>(frame * 7.0, frame * 13.0)).x - 0.5;
        lin *= 1.0 + n * grain * (1.4 - y);
    }
    var out = vec4<f32>(max(lin, vec3<f32>(0.0)) * c.a, c.a) * (mask * gain);
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(7u) + 0.5), uv, 0.0);
        let sh = shadows / max(max(shadows.r, max(shadows.g, shadows.b)), 1e-3);
        let hi = highlights / max(max(highlights.r, max(highlights.g, highlights.b)), 1e-3);
        let y0 = scurve((l - crush) / max(1.0 - crush, 1e-3), contrast);
        if (map_mode == 2u) {
            // Re-tone: swap the split factor the grade used for the map's (squared: light).
            let was = mix(vec3<f32>(1.0), mix(sh, hi, smoothstep(0.15, 0.75, y0)), split);
            let now = mix(vec3<f32>(1.0), mix(sh, hi, mix(smoothstep(0.15, 0.75, y0), f, map_amount)),
                          mix(split, 1.0, map_amount));
            let k = now / max(was, vec3<f32>(1e-3));
            out = vec4<f32>(out.rgb * k * k, out.a);
        } else if (map_mode == 3u) {
            // The same grain cells, a second factor (multiplies, so black stays black).
            let frame = floor((state.time % 600.0) * 24.0);
            let n = hash22(floor(uv * state.resolution.xy / 2.0) + vec2<f32>(frame * 7.0, frame * 13.0)).x - 0.5;
            out = vec4<f32>(out.rgb * max(1.0 + n * f * map_amount * (1.4 - y0), 0.0), out.a);
        }
        out *= map_gate(map_mode, f, map_amount);
    }
    return out;
}
