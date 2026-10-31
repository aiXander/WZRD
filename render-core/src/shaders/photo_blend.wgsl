// The preview's wall photo, dark↔lit: bakes `mix(dark, lit, amount)` into one
// cached texture that `fs_preview` then samples like any photo. Runs once per
// value the slider lands on, never per frame.
//
// Sources and target are Rgba8UnormSrgb, so the mix is in linear light.
// Prepended with `fullscreen_vs.wgsl` (dest uv: origin top-left) by `gpu.rs`.

@group(0) @binding(0) var dark_tex: texture_2d<f32>;
@group(0) @binding(1) var lit_tex: texture_2d<f32>;
@group(0) @binding(2) var photo_sampler: sampler;
// x = amount: 0 = dark, 1 = lit.
@group(0) @binding(3) var<uniform> blend: vec4<f32>;

@fragment
fn fs_photo_blend(in: VsOut) -> @location(0) vec4<f32> {
    let dark = textureSampleLevel(dark_tex, photo_sampler, in.uv, 0.0).rgb;
    let lit = textureSampleLevel(lit_tex, photo_sampler, in.uv, 0.0).rgb;
    return vec4<f32>(mix(dark, lit, blend.x), 1.0);
}
