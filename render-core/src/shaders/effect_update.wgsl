// The memory update's entry point (shader-memory K1, K4, K6). Appended after
// `effect_main.wgsl` only when the effect body defines `fn update(uv)`, so an effect
// without memory compiles exactly as before.
//
// The pass renders into the layer's memory texture, which covers `layer.layer_box`
// texel for texel at canvas resolution: `in.uv` spans the texture, mapped here to
// canvas uv, so `update` reads every accessor (`sample_image`, `sample_mask`,
// `region_*`, `surface_*`) at the same uv `effect()` does. No mask argument: the mask
// cuts once, in `effect()`. One scissored draw per region of the layer, each with
// that region's own `LayerParams`.

@fragment
fn fs_update(in: VsOut) -> @location(0) vec4<f32> {
    let uv = mix(layer.layer_box.xy, layer.layer_box.zw, in.uv);
    return _memory_sanitize(update(uv));
}
