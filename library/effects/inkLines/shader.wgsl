// inkLines — extended difference of Gaussians, the line-art filter.
// Library footage effect. Audio: drive `threshold`.
//
// Winnemöller's XDoG: D = G(s) - G(1.6 s), sharpened S = G(s) + p D, then a
// soft threshold on S. Because it reads two blurs, per-frame noise that makes
// a Sobel crawl mostly cancels: the scale (`radius`) picks which forms get a
// line. Two 8-tap rings and the centre stand in for the Gaussians.
// Surface (`map`, `map_mode`, `map_amount`), one read only while the fader is
// up: Mask / Reveal gate the lines; Trace inks the map's own lines (the wall's
// drawing: lineart, edges, region outlines) in the `ink` colour where the clip
// gives light, lit in modes 0 and 2, cut as black ink in the woodcut; Detail draws more of the clip's
// lines where the map is bright and fewer where it is dark.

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

// The colour at full brightness, so a dark pixel can still light a line.
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

const RING_COS = array<f32, 8>(1.0, 0.7071, 0.0, -0.7071, -1.0, -0.7071, 0.0, 0.7071);
const RING_SIN = array<f32, 8>(0.0, 0.7071, 1.0, 0.7071, 0.0, -0.7071, -1.0, -0.7071);

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let radius = max(f_param(0u), 0.25);
    let sharpen = f_param(1u);
    let threshold = f_param(2u);
    let softness = f_param(3u);
    let mode = round(f_param(4u));
    let colorize = clamp(f_param(5u), 0.0, 1.0);
    let gain = f_param(6u);
    let map_mode = round(f_param(8u));
    let amount = clamp(f_param(9u), 0.0, 1.0);

    var cs = RING_COS;
    var sn = RING_SIN;
    let r = radius / max(state.resolution.xy, vec2<f32>(1.0));
    let c = fx_in(uv);
    let l0 = sqrt(max(dot(c.rgb, LUMA), 0.0));
    var a1 = 0.0;
    var a2 = 0.0;
    var body = c.rgb;
    for (var i = 0; i < 8; i = i + 1) {
        let d = vec2<f32>(cs[i], sn[i]);
        let t1 = tap(uv + d * r);
        // the outer ring is turned 22.5° so the two don't share a grid
        let t2 = tap(uv + vec2<f32>(d.x * 0.9239 - d.y * 0.3827, d.x * 0.3827 + d.y * 0.9239) * r * 1.8);
        a1 += sqrt(max(dot(t1.rgb, LUMA), 0.0));
        a2 += sqrt(max(dot(t2.rgb, LUMA), 0.0));
        body += t1.rgb;
    }
    a1 /= 8.0;
    a2 /= 8.0;
    let g1 = mix(l0, a1, 0.7);
    let g2 = mix(a1, a2, 0.75);
    var dog = g1 - g2;

    // Surface: one read while the fader is up.
    var lift = 1.0;     // Mask / Reveal
    var drawn = 0.0;    // Trace: the map's lines
    if (amount > 0.0) {
        let id = u32(f_param(7u));
        if (map_mode < 1.5) {
            let f = conditioning_field(id, uv, radius / max(state.resolution.y, 1.0));
            lift = select(mix(1.0, f, amount), smoothstep(amount - 0.1, amount, f), map_mode > 0.5);
        } else if (map_mode < 2.5) {
            drawn = amount * smoothstep(0.15, 0.6, conditioning_field(id, uv, 1.0 / max(state.resolution.y, 1.0)))
                  * smoothstep(0.0, 0.14, g2);    // lit by the clip: black stays black
        } else {
            // Detail: the edge response ×0.35 off the field … ×2.8 on it
            let f = conditioning_field(id, uv, 4.0 * radius / max(state.resolution.y, 1.0));
            dog = dog * exp2(amount * (2.0 * f - 1.0) * 1.5);
        }
    }
    let s = g1 + sharpen * dog;
    // T(u) = 1 for u >= eps, else 1 + tanh(phi (u - eps)): the paper's soft threshold
    let paper = select(1.0 + tanh(softness * (s - threshold)), 1.0, s >= threshold);

    var light = 0.0;
    if (mode < 0.5) {
        // Only the dark side of an edge: one clean line, not a double.
        light = clamp(tanh(softness * (-dog * sharpen - threshold)), 0.0, 1.0);
    } else if (mode < 1.5) {
        light = paper;
    } else {
        light = (1.0 - paper) * smoothstep(0.0, 0.14, g2);
    }

    let ink = c_param(0u).rgb;
    let colour = mix(hue_of(body / 9.0), ink * ink, colorize);
    if (amount > 0.0) {
        var rgb = colour * light;
        var a = light;
        if (mode > 0.5 && mode < 1.5) {
            rgb = rgb * (1.0 - drawn);              // woodcut: the wall's lines cut as ink
            a = a * (1.0 - drawn);
        } else {
            rgb = max(rgb, ink * ink * drawn);      // lit lines: the wall's lines in ink
            a = max(a, drawn);
        }
        return vec4<f32>(rgb, a) * (mask * gain * lift);
    }
    return vec4<f32>(colour * light, light) * (mask * gain);
}
