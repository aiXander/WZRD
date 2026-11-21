// Bench only: a master effect adding a blur of the composite (its soft image).
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let c = sample_image(uv);
    return vec4<f32>(c.rgb + sample_image_blur(uv, 0.04).rgb * f_param(0u), c.a) * mask;
}
