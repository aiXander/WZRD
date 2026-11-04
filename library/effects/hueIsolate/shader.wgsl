// hueIsolate — one colour survives.
// Library footage effect. Audio: drive `hue`.
//
// AI footage tends to be every colour at once; a single surviving hue reads as
// a decision. The selection is in Oklab so a width means the same on every hue;
// low-chroma pixels never qualify, whatever their angle, or the greys sparkle.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Tint turns the surviving hue by the map (up to a full turn), so each part
// of the wall keeps its own colour (one per region on `regions_color`);
// Width opens the band up to +0.4 where the map is white.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
// Neighbour reads clamp into the box, or its edge pulls in a dark seam.
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

const TAU: f32 = 6.2831853;

fn cbrt(v: vec3<f32>) -> vec3<f32> {
    return pow(max(v, vec3<f32>(1e-6)), vec3<f32>(1.0 / 3.0));
}

// Mask and Reveal, the shared map modes; 1 for this effect's own modes.
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let hue = f_param(0u);
    let width = max(f_param(1u), 0.005);
    let rest = f_param(2u);
    let boost = f_param(3u);
    let gain = f_param(5u);
    let map_mode = u32(f_param(7u) + 0.5);
    let map_amount = clamp(f_param(8u), 0.0, 1.0);

    let c = fx_in(uv);
    let s = max(c.rgb / max(c.a, 1e-4), vec3<f32>(0.0));
    let lms = cbrt(vec3<f32>(0.4122214708 * s.r + 0.5363325363 * s.g + 0.0514459929 * s.b,
                             0.2119034982 * s.r + 0.6806995451 * s.g + 0.1073969566 * s.b,
                             0.0883024619 * s.r + 0.2817188376 * s.g + 0.6299787005 * s.b));
    let a = 1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z;
    let b = 0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z;
    let chroma = length(vec2<f32>(a, b));
    // `scroll` is integrated in bars (descriptor), so riding it never jumps the hue.
    let scroll = i_param(4u);
    let h = atan2(b, a) / TAU;
    let aim = h - hue - scroll;
    let dist = abs(aim - floor(aim + 0.5));
    let keep = (1.0 - smoothstep(width * 0.6, width, dist)) * smoothstep(0.015, 0.05, chroma);

    let grey = vec3<f32>(dot(s, LUMA));
    let pop = max(mix(grey, s, 1.0 + boost), vec3<f32>(0.0));
    var out = vec4<f32>(mix(grey * rest * rest, pop, keep) * c.a, c.a) * (mask * gain);
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(6u) + 0.5), uv, 0.0);
        if (map_mode >= 2u) {
            // Tint turns the kept hue by up to a turn; Width opens the band by up to 0.4.
            let aim2 = aim - select(0.0, f * map_amount, map_mode == 2u);
            let width2 = width + select(0.0, 0.4 * f * map_amount, map_mode == 3u);
            let dist2 = abs(aim2 - floor(aim2 + 0.5));
            let keep2 = (1.0 - smoothstep(width2 * 0.6, width2, dist2)) * smoothstep(0.015, 0.05, chroma);
            out = vec4<f32>(mix(grey * rest * rest, pop, keep2) * c.a, c.a) * (mask * gain);
        }
        out *= map_gate(map_mode, f, map_amount);
    }
    return out;
}
