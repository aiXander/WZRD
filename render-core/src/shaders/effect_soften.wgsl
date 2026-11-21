// The soft image's writer: the layer's `image` exactly as `sample_image` returns it
// (placement, fit, a clip fade, the decode), copied into the canvas-sized texture a
// blurred read samples (`sample_image_blur`, binding 14). One engine pipeline, drawn
// once per pass of a layer whose effect asks, through a bind group whose binding 14
// is the dummy (so `sample_image_blur` itself is never reached here).

@fragment
fn fs_soften(in: VsOut) -> @location(0) vec4<f32> {
    return sample_image(in.uv);
}
