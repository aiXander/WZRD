// A bake's mip chain (shader-memory P1): each level halves the one above with the
// binomial `[1 3 3 1] / 8` kernel, edges clamped, exactly as the surface bundle's mips
// (`surface.rs::downsample`): a box filter's blocks would show through the B-spline
// that a blurred `sample_prepared` reads.
//
// Vertex stage: `fullscreen_vs.wgsl`, prepended by `gpu.rs`.

@group(0) @binding(0) var src: texture_2d<f32>;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var k = array<f32, 4>(0.125, 0.375, 0.375, 0.125);
    let p = vec2<i32>(in.pos.xy) * 2 - 1;
    let top = vec2<i32>(textureDimensions(src)) - 1;
    var acc = vec4<f32>(0.0);
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let at = clamp(p + vec2<i32>(i, j), vec2<i32>(0), top);
            acc += k[i] * k[j] * textureLoad(src, at, 0);
        }
    }
    return acc;
}
