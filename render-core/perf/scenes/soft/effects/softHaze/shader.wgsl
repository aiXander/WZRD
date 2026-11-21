// Bench only: a canvas-sized memory that spreads by a blurred read of itself
// (`sample_feedback_blur`: the memory's mips, remade after the update).
fn update(uv: vec2<f32>) -> vec4<f32> {
    let p = vec2<f32>(0.5) + 0.3 * vec2<f32>(cos(state.time), sin(state.time * 1.3));
    let dot = smoothstep(0.03, 0.0, distance(uv, p));
    return max(vec4<f32>(dot), sample_feedback_blur(uv, 0.02) * f_param(0u));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    return (sample_feedback(uv) + sample_feedback_blur(uv, 0.08)) * 0.3 * mask;
}
