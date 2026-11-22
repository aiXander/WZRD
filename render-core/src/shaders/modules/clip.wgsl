// #import clip — reading the layer's `image` (a clip, a still, or the stage before)
// inside its placement box. `sample_image` is transparent outside the box; an
// effect that displaces or blurs wants the edge texel instead, which is `tap`.

// The one place an effect reads its input.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// Where the image has picture in canvas uv, as (min corner), (max corner): its box,
// or the whole canvas along an axis a mirror fill tiles (`image_extent`).
fn box_lo() -> vec2<f32> { return image_extent().xy; }
fn box_hi() -> vec2<f32> { return image_extent().zw; }

fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }

fn clamp_box(uv: vec2<f32>) -> vec2<f32> { return clamp(uv, box_lo(), box_hi()); }

// The image with its edges held: a displaced or neighbour read never falls off it.
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }
