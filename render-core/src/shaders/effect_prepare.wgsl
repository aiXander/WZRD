// The bake's entry point (shader-memory P1). Appended after `effect_main.wgsl` only
// when the effect body defines `fn prepare(uv)`, so an effect without one compiles
// exactly as before.
//
// The pass renders into the layer's bake, which covers `layer.layer_box` texel for
// texel at canvas resolution, one scissored tile per frame (P2): `in.uv` spans the
// texture, mapped here to canvas uv, so `prepare` reads the surface at the same uv
// `effect()` does. Sanitized like a memory (K6), so one NaN can't poison the mips.

@fragment
fn fs_prepare(in: VsOut) -> @location(0) vec4<f32> {
    let uv = mix(layer.layer_box.xy, layer.layer_box.zw, in.uv);
    return _memory_sanitize(prepare(uv));
}
