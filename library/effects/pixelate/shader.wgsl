// pixelate — big square pixels, optionally rounded into LED dots.
// Library clip effect (gig F1). Audio: drive `size`.
//
// The grid is anchored at the clip box's corner in output pixels, so
// blocks stay put when the box moves. `dot` > 0 shrinks each block to a
// round dot with dark gaps between (reads well on fabric).
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate each block by the
// map averaged over it (the wall's lines drawn in blocks); Detail splits the
// blocks where the map is white into halves and quarters, a quadtree that
// renders the wall's carvings fine and its plain stone coarse.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// One block of `size` output pixels at `uv`, times `mask` × `k`.
fn block(uv: vec2<f32>, size: f32, mask: f32, k: f32) -> vec4<f32> {
    let dot_amt = clamp(f_param(1u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let origin = layer.image_box.xy;
    let p = (uv - origin) * res / size;
    let cell = floor(p);
    let c = fx_in(origin + (cell + 0.5) * size / res);

    // Dot shape: radius shrinks from the cell's corner (0) to a circle
    // inscribed with a gap (1); soft edge one output pixel wide.
    let d = length(fract(p) - 0.5) * size;
    let radius = mix(size, 0.42 * size, dot_amt);
    let shape = 1.0 - smoothstep(radius - 1.0, radius, d);
    return c * (shape * mask * k);
}

// The map averaged over the block of `size` px that holds `uv`.
fn map_cell(uv: vec2<f32>, size: f32) -> f32 {
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let origin = layer.image_box.xy;
    let centre = origin + (floor((uv - origin) * res / size) + 0.5) * size / res;
    return conditioning_field(u32(f_param(3u) + 0.5), centre, size / res.y);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let size = max(f_param(0u), 1.0);   // output pixels
    let gain = f_param(2u);
    let map_mode = round(f_param(4u));
    let map_amt = clamp(f_param(5u), 0.0, 1.0);
    if (map_amt > 0.0) {
        if (map_mode < 0.5) {
            return block(uv, size, mask, gain * mix(1.0, map_cell(uv, size), map_amt));
        }
        if (map_mode < 1.5) {
            return block(uv, size, mask, gain * smoothstep(map_amt - 0.1, map_amt, map_cell(uv, size)));
        }
        // Detail: a block splits in four where the map over it passes a threshold
        // the fader lowers (all-white blocks split first; at 1, any trace of the
        // feature), and its quarters again past a higher one. Squared, because a
        // line map averaged over a block sits low (0–0.3).
        let ride = (1.0 - map_amt) * (1.0 - map_amt);
        var s = size;
        if (map_cell(uv, s) > ride && s >= 2.0) {
            s = s * 0.5;
            if (map_cell(uv, s) > 0.15 + 0.85 * ride && s >= 2.0) {
                s = s * 0.5;
            }
        }
        return block(uv, s, mask, gain);
    }
    return block(uv, size, mask, gain);
}
