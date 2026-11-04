// mirror — fold or flip the clip inside its own box.
// Library clip effect (gig F1). Audio: drive `sway` (or `axis`).
//
// mode 0 = left half mirrored onto the right, 1 = top onto bottom,
// 2 = quad (both), 3 = flip horizontal, 4 = flip vertical (Resolume's Flip).
// In the fold modes the axis sits at `axis` and drifts by ±`sway` once
// every two bars; folded uvs mirror-repeat, so an off-centre axis never
// opens a hole.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the
// wall's map; Warp pushes the folded picture along the map's gradient (each
// region bulges around its own centre on `regions_distance`); Delay offsets the
// sway by the map, so the fold seam ripples across the wall's contours.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const TAU: f32 = 6.2831853;

fn tri(x: f32) -> f32 {
    return 1.0 - abs(fract(x * 0.5) * 2.0 - 1.0);
}

fn fold(x: f32, ax: f32) -> f32 {
    return tri(select(2.0 * ax - x, x, x < ax));
}

// The folded clip at output `uv`. `push` moves the box-local read (box units),
// `delay` the sway's phase (sway cycles): both 0 without a surface map.
fn mirrored(uv: vec2<f32>, push: vec2<f32>, delay: f32) -> vec4<f32> {
    let mode = round(f_param(0u));
    let bars = state.time * state.bpm / 240.0;
    let ax = f_param(1u) + f_param(2u) * sin(bars * 0.5 * TAU + delay * TAU);

    // A flipped clip's box has its min edge past its max edge: work in the clip's
    // own frame (a signed size), so a flip mirrors the whole result.
    let b = layer.image_box;
    let lo = b.xy;
    let span = b.zw - b.xy;
    let size = select(max(span, vec2<f32>(1e-6)), min(span, vec2<f32>(-1e-6)), span < vec2<f32>(0.0));
    var l = (uv - lo) / size;
    if (l.x < 0.0 || l.y < 0.0 || l.x > 1.0 || l.y > 1.0) {
        return vec4<f32>(0.0);
    }
    l += push;
    if (mode < 0.5) {
        l.x = fold(l.x, ax);
    } else if (mode < 1.5) {
        l.y = fold(l.y, ax);
    } else if (mode < 2.5) {
        l = vec2<f32>(fold(l.x, ax), fold(l.y, ax));
    } else if (mode < 3.5) {
        l.x = 1.0 - l.x;
    } else {
        l.y = 1.0 - l.y;
    }
    return fx_in(lo + l * size);
}

fn map_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(4u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let gain = f_param(3u);
    let map_mode = round(f_param(5u));
    let map_amt = clamp(f_param(6u), 0.0, 1.0);
    if (map_amt > 0.0) {
        if (map_mode < 0.5) {
            let light = mix(1.0, map_field(uv, 0.0), map_amt);
            return mirrored(uv, vec2<f32>(0.0), 0.0) * (mask * gain * light);
        }
        if (map_mode < 1.5) {
            let light = smoothstep(map_amt - 0.1, map_amt, map_field(uv, 0.0));
            return mirrored(uv, vec2<f32>(0.0), 0.0) * (mask * gain * light);
        }
        if (map_mode < 2.5) {
            // Warp: one-sided differences at a soft scale, pushed in box units
            // (tri() mirror-repeats a push past the edge back in).
            let blur = 0.012;
            let e = vec2<f32>(blur * state.resolution.y / max(state.resolution.x, 1.0), blur);
            let f0 = map_field(uv, blur);
            let g = vec2<f32>(map_field(uv + vec2<f32>(e.x, 0.0), blur) - f0,
                              map_field(uv + vec2<f32>(0.0, e.y), blur) - f0);
            return mirrored(uv, g * (map_amt * 0.3), 0.0) * (mask * gain);
        }
        let delay = map_field(uv, 0.02) * map_amt * 0.25;
        return mirrored(uv, vec2<f32>(0.0), delay) * (mask * gain);
    }
    return mirrored(uv, vec2<f32>(0.0), 0.0) * (mask * gain);
}
