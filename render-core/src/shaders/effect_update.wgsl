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

//
// Steps (K13): a memory with `"steps": n` runs n of these passes a frame, back to
// back, each its own render pass so step k + 1 reads step k's picture. Each draw's
// instance index is how many steps of the frame follow it (`_memory_back`), which
// `feedback_age()` subtracts. At reduced scale the texture is smaller and `in.uv`
// still spans it, so `uv` is the canvas uv of the memory texel's centre.

struct _UpdateVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) back: u32,
};

@vertex
fn vs_update(@builtin(vertex_index) idx: u32, @builtin(instance_index) back: u32) -> _UpdateVsOut {
    // `vs_main`'s triangle (an entry point can't be called).
    let uv = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    var out: _UpdateVsOut;
    out.pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(uv.x, 1.0 - uv.y);
    out.back = back;
    return out;
}

@fragment
fn fs_update(in: _UpdateVsOut) -> @location(0) vec4<f32> {
    _memory_back = in.back;
    let uv = mix(layer.layer_box.xy, layer.layer_box.zw, in.uv);
    return _memory_sanitize(update(uv));
}
