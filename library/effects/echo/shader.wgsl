// echo — a video-feedback tunnel (a memory effect: shader-memory K1).
//
// `update`: last frame's memory, read zoomed by `zoom` per second and turned by
// `spin` around the region's centroid (each region its own tunnel; a merged group
// one), faded by `decay` and hue-shifted by `hue`, with the clip's bright parts
// (over `threshold`) written on top. So the echoes of light travel outward
// (zoom > 1) or inward (< 1) and spiral. `effect`: the clip × `base` with the echoes
// over it. Memory reads 0 past the layer's box, so the tunnel dies at its edge.
//
// `decay` (K15): 0 = no echo, 1 = echoes never fade; retention per second = decay⁴.

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

fn decay_factor(decay: f32) -> f32 {
    let d = clamp(decay, 0.0, 1.0);
    return select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0);
}

// Rotate a colour's hue by `turns` (YIQ chroma rotation: keeps luma).
fn hue_turn(c: vec3<f32>, turns: f32) -> vec3<f32> {
    let y = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    let i = dot(c, vec3<f32>(0.596, -0.274, -0.322));
    let q = dot(c, vec3<f32>(0.211, -0.523, 0.312));
    let a = turns * 6.2831853;
    let i2 = i * cos(a) - q * sin(a);
    let q2 = i * sin(a) + q * cos(a);
    let rgb = vec3<f32>(y + 0.956 * i2 + 0.621 * q2, y - 0.272 * i2 - 0.647 * q2, y - 1.106 * i2 + 1.703 * q2);
    return max(rgb, vec3<f32>(0.0));
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    let thr = f_param(0u);
    let zoom = max(f_param(2u), 0.05);
    let spin = radians(f_param(3u));
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    // Pixel space, so the turn is round on a non-square canvas.
    let centre = region_centroid() * res;
    let d = uv * res - centre;
    let s = pow(zoom, state.dt);
    let a = -spin * state.dt;
    let src = centre + vec2<f32>(d.x * cos(a) - d.y * sin(a), d.x * sin(a) + d.y * cos(a)) / s;
    let prev = sample_feedback(src / res).rgb * decay_factor(f_param(1u));
    let echo = hue_turn(prev, f_param(4u) * state.dt);
    let c = fx_in(uv);
    let b = sqrt(max(dot(c.rgb, LUMA), 0.0));
    let emit = c.rgb * smoothstep(thr, thr + 0.15, b);
    return vec4<f32>(max(echo, emit), 0.0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let base = f_param(5u);
    let gain = f_param(6u);
    let shown = max(fx_in(uv).rgb * base, sample_feedback(uv).rgb);
    return vec4<f32>(shown, clamp(max(shown.r, max(shown.g, shown.b)), 0.0, 1.0)) * (mask * gain);
}
