// rgbSplit — red and blue pulled apart along a slowly spinning direction.
// Library clip effect (gig F1, Resolume's Shift RGB). Audio: drive `amount`.
//
// Red reads at +offset, green in place, blue at −offset; alpha is the max
// of the three so the fringes light up past the clip's edge. Displaced
// reads are clamped into the clip box (no black seams at the box edge);
// pixels outside the box stay dark.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the
// wall's map; Warp adds a split along the map's gradient (colour fringes that
// stand out from the wall's own lines); Split scales the offset by the map, so
// the picture tears apart only on the wall's features and stays clean elsewhere.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const TAU: f32 = 6.2831853;

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }

fn in_box(uv: vec2<f32>) -> bool {
    return all(uv >= box_lo()) && all(uv <= box_hi());
}

fn clamp_box(uv: vec2<f32>) -> vec2<f32> {
    return clamp(uv, box_lo(), box_hi());
}

// The spinning offset, uv units (x already divided by the aspect).
fn split_offset() -> vec2<f32> {
    let amount = f_param(0u);   // uv units of canvas height
    let angle = f_param(1u);    // turns
    // `spin` (turns per bar) is integrated: riding it bends the turn, never jumps it.
    let a = (angle + i_param(2u)) * TAU;
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    return vec2<f32>(cos(a) / aspect, sin(a)) * amount;
}

// The clip with red at `uv + o`, blue at `uv − o`, times `k`.
fn split(uv: vec2<f32>, o: vec2<f32>, k: f32) -> vec4<f32> {
    let r = fx_in(clamp_box(uv + o));
    let g = fx_in(uv);
    let bl = fx_in(clamp_box(uv - o));
    let c = vec4<f32>(r.r, g.g, bl.b, max(max(r.a, g.a), bl.a));
    return c * k;
}

fn map_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(4u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let gain = f_param(3u);
    let map_mode = round(f_param(5u));
    let map_amt = clamp(f_param(6u), 0.0, 1.0);
    if (!in_box(uv)) {
        return vec4<f32>(0.0);
    }
    if (map_amt > 0.0) {
        if (map_mode < 0.5) {
            let light = mix(1.0, map_field(uv, 0.0), map_amt);
            return split(uv, split_offset(), mask * gain * light);
        }
        if (map_mode < 1.5) {
            let light = smoothstep(map_amt - 0.1, map_amt, map_field(uv, 0.0));
            return split(uv, split_offset(), mask * gain * light);
        }
        if (map_mode < 2.5) {
            // Warp: one-sided differences at a soft scale; up to 0.1 canvas heights per unit of difference.
            let blur = 0.008;
            let aspect = state.resolution.x / max(state.resolution.y, 1.0);
            let f0 = map_field(uv, blur);
            let g = vec2<f32>(map_field(uv + vec2<f32>(blur / aspect, 0.0), blur) - f0,
                              map_field(uv + vec2<f32>(0.0, blur), blur) - f0);
            let o = split_offset() + g * vec2<f32>(1.0 / aspect, 1.0) * (map_amt * 0.1);
            return split(uv, o, mask * gain);
        }
        // Split: the offset × 0 on black … × 4 on white (× 1 at amount 0).
        let k = mix(1.0, 4.0 * map_field(uv, 0.006), map_amt);
        return split(uv, split_offset() * k, mask * gain);
    }
    return split(uv, split_offset(), mask * gain);
}
