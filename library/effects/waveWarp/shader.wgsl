// waveWarp — travelling sine waves ripple the clip sideways.
// Library clip effect (gig F1, Resolume's Wave Warp). Audio: drive `amp`.
//
// Displacement perpendicular to the wave fronts; `angle` turns the fronts
// (0 = horizontal fronts pushing pixels left/right). Displaced reads are
// clamped into the clip box; pixels outside the box stay dark.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the
// wall's map; Amp scales the ripple by the map (× 0 on black … × 3 on white);
// Delay shifts the wave's phase by the map, up to two waves, so the fronts bend
// around the wall's shapes (rings inside each region on `regions_distance`,
// relief bands on `depth_contours`).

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

// The rippled clip at `uv`: the push × `k`, the phase + `delay` waves, times
// `mask` × `g`.
fn rippled(uv: vec2<f32>, k: f32, delay: f32, mask: f32, g: f32) -> vec4<f32> {
    let amp = f_param(0u) * k;  // uv units of canvas height
    let freq = f_param(1u);     // waves per canvas height
    let angle = f_param(3u) * TAU;

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let p = uv * vec2<f32>(aspect, 1.0);
    let along = vec2<f32>(-sin(angle), cos(angle));   // across the fronts
    let push = vec2<f32>(cos(angle), sin(angle));     // along the fronts
    // `speed` (waves per bar) is integrated: riding it bends the drift, never jumps it.
    let w = sin((dot(p, along) * freq - i_param(2u) + delay) * TAU);
    let o = push * (w * amp) * vec2<f32>(1.0 / aspect, 1.0);
    return fx_in(clamp_box(uv + o)) * (mask * g);
}

fn map_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(5u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let gain = f_param(4u);
    let map_mode = round(f_param(6u));
    let map_amt = clamp(f_param(7u), 0.0, 1.0);
    if (!in_box(uv)) {
        return vec4<f32>(0.0);
    }
    if (map_amt > 0.0) {
        if (map_mode < 0.5) {
            return rippled(uv, 1.0, 0.0, mask, gain * mix(1.0, map_field(uv, 0.0), map_amt));
        }
        if (map_mode < 1.5) {
            return rippled(uv, 1.0, 0.0, mask, gain * smoothstep(map_amt - 0.1, map_amt, map_field(uv, 0.0)));
        }
        // Amp and Delay read broad, so the ripple bends without a seam.
        let f = map_field(uv, 0.01);
        if (map_mode < 2.5) {
            return rippled(uv, mix(1.0, 3.0 * f, map_amt), 0.0, mask, gain);
        }
        return rippled(uv, 1.0, 2.0 * f * map_amt, mask, gain);
    }
    return rippled(uv, 1.0, 0.0, mask, gain);
}
