// solarize — fold the tone curve.
// Library footage effect. Audio: drive `phase`.
//
// Each channel's encoded value goes through a triangle wave. Where the curve
// turns round, a smooth gradient becomes a line: edges nobody drew. One tap and
// one of the cheapest strong looks here. Below a small luma the result fades
// out, so `phase` can't light what the clip leaves black.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Delay offsets the fold phase by the map, so the folds crawl across the
// wall's shapes (with `speed`, a ripple travelling over them); Folds adds up to
// 3× the folds where the map is white.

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

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

fn tri(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(1.0) - abs(vec3<f32>(1.0) - (v - 2.0 * floor(v * 0.5)));
}

// Mask and Reveal, the shared map modes; 1 for this effect's own modes.
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let folds = f_param(0u);
    let phase = f_param(1u);
    let spread = f_param(2u);
    let saturation = f_param(3u);
    let gain = f_param(5u);
    let map_mode = u32(f_param(7u) + 0.5);
    let map_amount = clamp(f_param(8u), 0.0, 1.0);

    let c = fx_in(uv);
    let enc = sqrt(max(c.rgb / max(c.a, 1e-4), vec3<f32>(0.0)));
    let l = dot(enc, LUMA);
    // `speed` integrated in bars (descriptor), so riding it never jumps the folds.
    let ph = phase + i_param(4u);
    let x = enc * folds + vec3<f32>(ph - spread, ph, ph + spread);
    let t = tri(x);
    let col = mix(vec3<f32>(dot(t, LUMA)), t, saturation) * smoothstep(0.0, 0.08, l);
    let lin = max(col, vec3<f32>(0.0));
    var out = vec4<f32>(lin * lin * c.a, c.a) * (mask * gain);
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(6u) + 0.5), uv, 0.0);
        var folds2 = folds;
        var ph2 = ph;
        if (map_mode == 2u) {
            ph2 += 2.0 * f * map_amount;   // one whole fold period at full
        } else if (map_mode == 3u) {
            folds2 *= 1.0 + 2.0 * f * map_amount;   // up to 3× the folds
        }
        let x2 = enc * folds2 + vec3<f32>(ph2 - spread, ph2, ph2 + spread);
        let t2 = tri(x2);
        let col2 = mix(vec3<f32>(dot(t2, LUMA)), t2, saturation) * smoothstep(0.0, 0.08, l);
        let lin2 = max(col2, vec3<f32>(0.0));
        out = vec4<f32>(lin2 * lin2 * c.a, c.a) * (mask * gain * map_gate(map_mode, f, map_amount));
    }
    return out;
}
