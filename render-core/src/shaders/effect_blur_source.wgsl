// The soft image's writer for an effect that defines its own (`fn blur_source(uv)`).
// Appended after `effect_main.wgsl` only then, so an effect without one compiles
// exactly as before and its soft image is filled by `effect_soften.wgsl`.
//
// The pass renders into level 0 of the layer's soft image, which covers the canvas, so
// `in.uv` is canvas uv. Sanitized like a memory (K6): one NaN can't poison the mips.

@fragment
fn fs_soften(in: VsOut) -> @location(0) vec4<f32> {
    return _memory_sanitize(blur_source(in.uv));
}
