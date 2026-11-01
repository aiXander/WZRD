// The preview's room photo, dark↔lit: bakes `dark^(1-amount) · lit^amount` into
// one cached texture that `fs_preview` then samples like any photo. Runs once per
// value the slider lands on, never per frame.
//
// Geometric, because the slider is a room-brightness control and the photos sit
// stops apart (the kasbah's lit crop is 20× its dark surface): a linear mix is
// almost all lit by 10%, this moves evenly in stops, like an exposure dial.
//
// Sources and target are Rgba8UnormSrgb, so this works in linear light.
// Prepended with `fullscreen_vs.wgsl` (dest uv: origin top-left) by `gpu.rs`.

@group(0) @binding(0) var dark_tex: texture_2d<f32>;
@group(0) @binding(1) var lit_tex: texture_2d<f32>;
@group(0) @binding(2) var photo_sampler: sampler;
// x = amount: 0 = dark, 1 = lit.
@group(0) @binding(3) var<uniform> blend: vec4<f32>;

// Keeps log() finite on a pure black texel. Below one sRGB step, so invisible.
const PHOTO_FLOOR: f32 = 1.0 / 4096.0;

@fragment
fn fs_photo_blend(in: VsOut) -> @location(0) vec4<f32> {
    let dark = max(textureSampleLevel(dark_tex, photo_sampler, in.uv, 0.0).rgb, vec3<f32>(PHOTO_FLOOR));
    let lit = max(textureSampleLevel(lit_tex, photo_sampler, in.uv, 0.0).rgb, vec3<f32>(PHOTO_FLOOR));
    return vec4<f32>(exp(mix(log(dark), log(lit), blend.x)), 1.0);
}
