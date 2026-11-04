// The slots' entry point (shader-memory K12). Appended after `effect_main.wgsl`
// (and `effect_update.wgsl`) only when the effect body defines `fn tick(i: u32)`, so
// an effect without slots compiles exactly as before.
//
// The pass renders into a 64×1 `Rgba32Float` target, one fragment per slot: texel x
// is slot `i`. It runs once per layer per frame, before the updates, with the
// LayerParams of the layer's first drawing region (lowest `region_index`). No uv, no
// mask: index per-region state by `i` against `region_count()`.

struct _TickVsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_tick(@builtin(vertex_index) idx: u32) -> _TickVsOut {
    // `vs_main`'s triangle (an entry point can't be called).
    let uv = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    var out: _TickVsOut;
    out.pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_tick(in: _TickVsOut) -> @location(0) vec4<f32> {
    return _slots_sanitize(tick(u32(in.pos.x)));
}
