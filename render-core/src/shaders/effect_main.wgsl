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
    // The `@bypass` override: the pass hands on what it reads (the previous stage,
    // or the layer's clip), so a chain plays as if the effect weren't in it, with
    // no rebuild. Uniform branch: an effect that isn't bypassed pays one compare.
    var e: vec4<f32>;
    if (layer.bypass > 0.5) {
        e = sample_image(in.uv) * mask;
    } else {
        e = effect(in.uv, mask);
    }
    // Premultiplied + additive, so scaling all four lanes is a true fade.
    let c = _layer_fade(e) * layer.opacity;
    // The `@wall` override (W1). The branch is uniform (one value per draw) and
    // required: at 0 no surface tap runs and the output is bit-identical to a layer
    // without the override; a bare `mix` would pay ~8 taps on every pixel.
    if (layer.wall <= 0.0) {
        return c;
    }
    return c * mix(1.0, wall_weight(in.uv), layer.wall);
}
