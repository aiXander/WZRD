// Bench effect (perf scenario `memory-canvas`): one canvas-sized memory with a 3×3
// neighbourhood update, the heaviest shape Phase 3 allows (K7: one full pass over
// the box). Diffuses last frame's memory, decays it and drops a moving spot in.
fn update(uv: vec2<f32>) -> vec4<f32> {
    let px = 1.0 / max(state.resolution.xy, vec2<f32>(1.0));
    var sum = vec4<f32>(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            sum += sample_feedback(uv + vec2<f32>(f32(i), f32(j)) * px);
        }
    }
    let spot = vec2<f32>(0.5 + 0.35 * sin(state.time * 1.3), 0.5 + 0.3 * cos(state.time * 0.9));
    let drop = exp(-dot(uv - spot, uv - spot) * 400.0);
    return max(sum / 9.0 * pow(f_param(0u), 4.0 * state.dt), vec4<f32>(drop));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    return vec4<f32>(sample_feedback(uv).rgb, 1.0) * mask;
}
