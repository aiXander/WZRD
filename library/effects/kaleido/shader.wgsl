// kaleido — mirrored-wedge kaleidoscope around the clip's centre.
// Library clip effect (gig F1). Audio: drive `zoom` or `twist`.
//
// Polar fold in the clip box's own (aspect-correct) space: the angle is
// folded into one mirrored wedge, `twist` bends the wedges into a spiral
// (Resolume's Bendoscope), and anything that lands outside the box
// mirror-repeats back in, so the fold never opens a hole.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the
// wall's map; Warp refracts the kaleidoscope through the map's shapes (the
// fold's input pushed along its gradient); Delay turns each part of the wall's
// wedges by the map, so the spin arrives later across its contours.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const TAU: f32 = 6.2831853;

// Mirrored repeat: 0→0, 1→1, 2→0, …
fn tri(x: vec2<f32>) -> vec2<f32> {
    return 1.0 - abs(fract(x * 0.5) * 2.0 - 1.0);
}

// Where the fold reads the clip for output `uv`. `push` moves the fold's input
// (box heights), `turn` adds to the spin (turns): both 0 without a surface map.
fn fold_src(uv: vec2<f32>, push: vec2<f32>, turn: f32) -> vec2<f32> {
    let segments = max(round(f_param(0u)), 1.0);
    let zoom = max(f_param(2u), 0.05);
    let twist = f_param(3u);    // radians per box-height of radius

    // A flipped clip's box has its min edge past its max edge: work in the clip's
    // own frame (a signed size), so a flip mirrors the whole result.
    let b = layer.image_box;
    let lo = b.xy;
    let span = b.zw - b.xy;
    let size = select(max(span, vec2<f32>(1e-6)), min(span, vec2<f32>(-1e-6)), span < vec2<f32>(0.0));
    let aspect = abs(size.x) * state.resolution.x / max(abs(size.y) * state.resolution.y, 1.0);
    let local = (uv - lo) / size;

    var p = (local - 0.5) * vec2<f32>(aspect, 1.0) + push;
    let r = length(p) / zoom;
    // `spin` (turns per bar) is integrated: riding it bends the turn, never jumps it.
    var a = atan2(p.y, p.x) + (i_param(1u) + turn) * TAU + twist * r;
    let wedge = TAU / segments;
    a = abs(fract(a / wedge) * wedge - 0.5 * wedge);
    p = vec2<f32>(cos(a), sin(a)) * r;

    return lo + tri(p / vec2<f32>(aspect, 1.0) + 0.5) * size;
}

fn map_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(5u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let gain = f_param(4u);
    let map_mode = round(f_param(6u));
    let map_amt = clamp(f_param(7u), 0.0, 1.0);
    if (map_amt > 0.0) {
        if (map_mode < 0.5) {
            let light = mix(1.0, map_field(uv, 0.0), map_amt);
            return fx_in(fold_src(uv, vec2<f32>(0.0), 0.0)) * (mask * gain * light);
        }
        if (map_mode < 1.5) {
            let light = smoothstep(map_amt - 0.1, map_amt, map_field(uv, 0.0));
            return fx_in(fold_src(uv, vec2<f32>(0.0), 0.0)) * (mask * gain * light);
        }
        if (map_mode < 2.5) {
            // Warp: one-sided differences at a soft scale; the push is in box heights.
            let blur = 0.012;
            let e = vec2<f32>(blur * state.resolution.y / max(state.resolution.x, 1.0), blur);
            let f0 = map_field(uv, blur);
            let g = vec2<f32>(map_field(uv + vec2<f32>(e.x, 0.0), blur) - f0,
                              map_field(uv + vec2<f32>(0.0, e.y), blur) - f0);
            let h = max(abs(layer.image_box.w - layer.image_box.y), 1e-6);
            return fx_in(fold_src(uv, g * (map_amt * 0.6 / h), 0.0)) * (mask * gain);
        }
        let turn = map_field(uv, 0.01) * map_amt * 0.35;
        return fx_in(fold_src(uv, vec2<f32>(0.0), turn)) * (mask * gain);
    }
    return fx_in(fold_src(uv, vec2<f32>(0.0), 0.0)) * (mask * gain);
}
