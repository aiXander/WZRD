// A mip chain the engine renders (`mips.rs`: a bake's, a soft image's, a memory's):
// each level halves the one above with the binomial `[1 3 3 1] / 8` kernel, edges
// clamped, as the surface bundle's mips (`surface.rs::downsample`): a box filter's
// blocks would show through the B-spline that a blurred read takes.
//
// The 4 × 4 kernel is four bilinear taps: each pair of neighbours weighs 1 : 3, which
// is one tap three quarters of the way to the heavier texel. A clamping sampler gives
// the clamped edge.
//
// Vertex stage: `fullscreen_vs.wgsl`, prepended by `gpu.rs`.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(src));
    // The middle of the 4 × 4 block under this texel, in source texels.
    let c = floor(in.pos.xy) * 2.0 + 1.0;
    let a = (c - 0.75) * texel;
    let b = (c + 0.75) * texel;
    return 0.25 * (textureSampleLevel(src, src_sampler, a, 0.0)
        + textureSampleLevel(src, src_sampler, vec2<f32>(b.x, a.y), 0.0)
        + textureSampleLevel(src, src_sampler, vec2<f32>(a.x, b.y), 0.0)
        + textureSampleLevel(src, src_sampler, b, 0.0));
}
