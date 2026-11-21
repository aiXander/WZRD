// Bench only: a clip plus its own blur at two widths (the layer's soft image).
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let c = sample_image(uv);
    let glow = sample_image_blur(uv, 0.01).rgb + sample_image_blur(uv, 0.06).rgb;
    return vec4<f32>(c.rgb + glow * f_param(0u), c.a) * mask;
}
