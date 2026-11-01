// inkLines — extended difference of Gaussians, the line-art filter.
// Library footage effect. Audio: drive `threshold`.
//
// Winnemöller's XDoG: D = G(s) - G(1.6 s), sharpened S = G(s) + p D, then a
// soft threshold on S. Because it reads two blurs, per-frame noise that makes
// a Sobel crawl mostly cancels: the scale (`radius`) picks which forms get a
// line. Two 8-tap rings and the centre stand in for the Gaussians.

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
    let dog = g1 - g2;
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
    return vec4<f32>(colour * light, light) * (mask * gain);
}
