// Bench effect (perf scenario `memory-steps`): `memoryCanvas`'s canvas-sized 3×3
// update, run as 4 steps a frame at ½ scale (shader-memory K13). K7 holds it to the
// same pixel work as one full-scale update (4 × ½² = 1), so its `memory` pass should
// cost what `memory-canvas`'s does, plus three render passes' overhead.
fn update(uv: vec2<f32>) -> vec4<f32> {
    let px = feedback_texel();
    var sum = vec4<f32>(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            sum += sample_feedback(uv + vec2<f32>(f32(i), f32(j)) * px);
        }
    }
    let spot = vec2<f32>(0.5 + 0.35 * sin(state.time * 1.3), 0.5 + 0.3 * cos(state.time * 0.9));
    let drop = exp(-dot(uv - spot, uv - spot) * 400.0);
    return max(sum / 9.0 * pow(f_param(0u), state.dt), vec4<f32>(drop));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    return vec4<f32>(sample_feedback(uv).rgb, 1.0) * mask;
}
