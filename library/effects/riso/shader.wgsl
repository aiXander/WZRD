// riso — two inks, a bit off register.
// Library footage effect. Audio: drive `offset`.
//
// Warm and cool separations of the clip, each read at its own offset and
// thresholded against its own random grain field. A static screen means only
// the image moves through it; `boil` re-rolls it at a low frame rate for a hand
// feel (fine grain, so the average brightness holds).
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Offset throws the plates up to 6× further off register where the map is
// white (the print slips on the wall's features); Tint swaps the two inks
// by the map, so the wall's shapes print in the other colour.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
// Neighbour reads clamp into the box, or its edge pulls in a dark seam.
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }

// x^c / (x^c + (1-x)^c): contrast that keeps 0 at 0 and 1 at 1. The pre-lift puts
// the pivot at 0.38, not 0.5: footage sits low and would otherwise crush.
fn scurve(x0: f32, c: f32) -> f32 {
    let x = pow(clamp(x0, 0.0, 1.0), 0.72);
    let p = pow(x, c);
    let q = pow(1.0 - x, c);
    return p / max(p + q, 1e-4);
}

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
}

// Mask and Reveal, the shared map modes; 1 for this effect's own modes.
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

// The two plates' tones (warm, cool) at offset `o` either way.
fn plates(uv: vec2<f32>, o: vec2<f32>, blacks: f32, contrast: f32) -> vec2<f32> {
    let a_rgb = sqrt(max(tap(uv + o).rgb, vec3<f32>(0.0)));
    let b_rgb = sqrt(max(tap(uv - o).rgb, vec3<f32>(0.0)));
    return vec2<f32>(
        scurve((dot(a_rgb, vec3<f32>(0.62, 0.33, 0.05)) - blacks) / max(1.0 - blacks, 1e-3), contrast),
        scurve((dot(b_rgb, vec3<f32>(0.05, 0.33, 0.62)) - blacks) / max(1.0 - blacks, 1e-3), contrast));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let grain = max(f_param(0u), 1.0);
    let offset_px = f_param(1u);
    let contrast = max(f_param(2u), 0.2);
    let blacks = f_param(3u);
    let speckle = clamp(f_param(4u), 0.0, 1.0);
    let boil = f_param(5u);
    let gain = f_param(6u);
    let map_mode = u32(f_param(8u) + 0.5);
    let map_amount = clamp(f_param(9u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let o = vec2<f32>(0.8, -0.6) * offset_px / res;
    let a_rgb = sqrt(max(tap(uv + o).rgb, vec3<f32>(0.0)));
    let b_rgb = sqrt(max(tap(uv - o).rgb, vec3<f32>(0.0)));
    let va = scurve((dot(a_rgb, vec3<f32>(0.62, 0.33, 0.05)) - blacks) / max(1.0 - blacks, 1e-3), contrast);
    let vb = scurve((dot(b_rgb, vec3<f32>(0.05, 0.33, 0.62)) - blacks) / max(1.0 - blacks, 1e-3), contrast);

    let frame = floor((state.time % 600.0) * boil);
    let cell = floor(uv * res / grain) + vec2<f32>(frame * 11.0, frame * 17.0);
    let n = hash22(cell);
    let ink_a = c_param(0u).rgb;
    let ink_b = c_param(1u).rgb;
    // speckle 1 is pure grain; lower flattens the plate and leaves grain at its edges
    let ta = 0.5 + (n.x - 0.5) * speckle;
    let tb = 0.5 + (n.y - 0.5) * speckle;
    let col = ink_a * ink_a * step(ta, va) * step(0.01, va) + ink_b * ink_b * step(tb, vb) * step(0.01, vb);
    var out = vec4<f32>(col, max(col.r, max(col.g, col.b))) * (mask * gain);
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(7u) + 0.5), uv, 0.0);
        if (map_mode >= 2u) {
            var v = vec2<f32>(va, vb);
            var ia = ink_a;
            var ib = ink_b;
            if (map_mode == 2u) {
                v = plates(uv, o * (1.0 + 5.0 * f * map_amount), blacks, contrast);
            } else {
                let k = smoothstep(0.25, 0.75, f) * map_amount;   // whole swaps, few muddy mixes
                ia = mix(c_param(0u).rgb, c_param(1u).rgb, k);
                ib = mix(c_param(1u).rgb, c_param(0u).rgb, k);
            }
            let col2 = ia * ia * step(ta, v.x) * step(0.01, v.x) + ib * ib * step(tb, v.y) * step(0.01, v.y);
            out = vec4<f32>(col2, max(col2.r, max(col2.g, col2.b))) * (mask * gain);
        }
        out *= map_gate(map_mode, f, map_amount);
    }
    return out;
}
