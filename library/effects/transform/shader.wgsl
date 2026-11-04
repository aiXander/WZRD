// transform — zoom, rotate, spin and pan the clip inside its box.
// Library clip effect (gig F1, Resolume's Transform). Audio: drive `zoom`.
//
// Works in the clip box's aspect-correct space around its centre. With
// `tile` = 1 the clip mirror-repeats past its edges (zooming out fills the
// region); with 0 it stays a single copy and the rest is dark.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the
// wall's map; Warp pushes the read along the map's gradient (the wall's shapes
// refract the picture); Zoom magnifies the clip where the map is white, a lens
// the shape of the wall's pale stone or lines.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const TAU: f32 = 6.2831853;

fn tri(x: vec2<f32>) -> vec2<f32> {
    return 1.0 - abs(fract(x * 0.5) * 2.0 - 1.0);
}

// Where the transform reads the clip for output `uv`. `push` moves the read
// (box heights), `lens` multiplies the zoom: 0 and 1 without a surface map.
fn transform_src(uv: vec2<f32>, push: vec2<f32>, lens: f32) -> vec2<f32> {
    let zoom = max(f_param(0u), 0.05) * lens;
    let rotate = f_param(1u);   // turns
    let pan = vec2<f32>(f_param(3u), f_param(4u));
    let tile = f_param(5u) > 0.5;

    // A flipped clip's box has its min edge past its max edge: work in the clip's
    // own frame (a signed size), so a flip mirrors the whole result.
    let b = layer.image_box;
    let span = b.zw - b.xy;
    let size = select(max(span, vec2<f32>(1e-6)), min(span, vec2<f32>(-1e-6)), span < vec2<f32>(0.0));
    let aspect = abs(size.x) * state.resolution.x / max(abs(size.y) * state.resolution.y, 1.0);
    let local = (uv - b.xy) / size;

    // `spin` (turns per bar) is integrated: riding it bends the turn, never jumps it.
    let a = (rotate + i_param(2u)) * TAU;
    let p = (local - 0.5) * vec2<f32>(aspect, 1.0) / zoom + push;
    let r = vec2<f32>(p.x * cos(a) + p.y * sin(a), -p.x * sin(a) + p.y * cos(a));
    var l = r / vec2<f32>(aspect, 1.0) + 0.5 - pan;
    if (tile) {
        l = tri(l);
    }
    return b.xy + l * size;
}

fn map_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(7u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let gain = f_param(6u);
    let map_mode = round(f_param(8u));
    let map_amt = clamp(f_param(9u), 0.0, 1.0);
    if (map_amt > 0.0) {
        if (map_mode < 0.5) {
            let light = mix(1.0, map_field(uv, 0.0), map_amt);
            return fx_in(transform_src(uv, vec2<f32>(0.0), 1.0)) * (mask * gain * light);
        }
        if (map_mode < 1.5) {
            let light = smoothstep(map_amt - 0.1, map_amt, map_field(uv, 0.0));
            return fx_in(transform_src(uv, vec2<f32>(0.0), 1.0)) * (mask * gain * light);
        }
        if (map_mode < 2.5) {
            // Warp: one-sided differences at a soft scale; the push is in box heights.
            let blur = 0.012;
            let e = vec2<f32>(blur * state.resolution.y / max(state.resolution.x, 1.0), blur);
            let f0 = map_field(uv, blur);
            let g = vec2<f32>(map_field(uv + vec2<f32>(e.x, 0.0), blur) - f0,
                              map_field(uv + vec2<f32>(0.0, e.y), blur) - f0);
            let h = max(abs(layer.image_box.w - layer.image_box.y), 1e-6);
            return fx_in(transform_src(uv, g * (map_amt * 0.4 / h), 1.0)) * (mask * gain);
        }
        // Zoom: up to 2.5× where the map is white, read broad so the lens has no seams.
        let lens = 1.0 + 1.5 * map_amt * map_field(uv, 0.02);
        return fx_in(transform_src(uv, vec2<f32>(0.0), lens)) * (mask * gain);
    }
    return fx_in(transform_src(uv, vec2<f32>(0.0), 1.0)) * (mask * gain);
}
