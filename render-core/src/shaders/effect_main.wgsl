// Shared vertex + fragment entry points. Sits after the effect body in
// every compiled shader, so `fs_main` calls into `effect()` (which the
// effect body must define).

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var uv = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    var pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    var out: VsOut;
    out.pos = pos;
    // Flip Y so authoring-space pixels (y-down) match shader UVs.
    out.uv = vec2<f32>(uv.x, 1.0 - uv.y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mask = sample_mask(in.uv);
    // The `@bypass` override (0..1 dry): at 1 the pass hands on what it reads (the
    // previous stage, or the layer's clip), so a chain plays as if the effect weren't
    // in it, with no rebuild; between, that input is mixed back in (the operator's
    // strength slider). Uniform branches: an effect at full strength pays two compares.
    var e: vec4<f32>;
    if (layer.bypass >= 1.0) {
        e = sample_image(in.uv) * mask;
    } else {
        e = effect(in.uv, mask);
        if (layer.bypass > 0.0) {
            e = mix(e, sample_image(in.uv) * mask, layer.bypass);
        }
    }
    // A blend that reads alpha (`alpha`, `multiply`, `luma`): never past 1, and under
    // `luma` the picture's brightness, whatever the effect returned. Uniform branch.
    if (layer.blend_alpha > 0.0) {
        let luma = dot(e.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        e.a = clamp(select(e.a, luma, layer.blend_alpha > 1.5), 0.0, 1.0);
    }
    // Premultiplied + additive, so scaling all four lanes is a true fade.
    return _layer_fade(e) * layer.opacity;
}
