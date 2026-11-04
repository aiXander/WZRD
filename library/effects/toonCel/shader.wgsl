// toonCel — real-time video abstraction after Winnemöller, Olsen & Gooch.
// Library footage effect. Audio: drive `outline`.
//
// A bilateral blur (17 taps: blurs inside a form, stops at its edge), then
// their soft quantization Q(x) = q + (dq/2) tanh(phi (x - q)) on luma only, so
// hue survives and a pixel near a band edge slides across instead of popping;
// that is what gave the paper its temporal coherence. Outlines are the DoG of
// the same taps, cut as unlit gaps. Band 0 is black.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Lines cuts the map's white as more unlit ink, so the wall's own drawing
// (`lineart_xdog`) becomes the cartoon's outlines.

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

const RING_COS = array<f32, 8>(1.0, 0.7071, 0.0, -0.7071, -1.0, -0.7071, 0.0, 0.7071);
const RING_SIN = array<f32, 8>(0.0, 0.7071, 1.0, 0.7071, 0.0, -0.7071, -1.0, -0.7071);

// Mask and Reveal, the shared map modes; 1 for this effect's own modes.
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let blur = max(f_param(0u), 0.25);
    let bands = max(round(f_param(1u)), 2.0);
    let softness = f_param(2u);
    let outline = clamp(f_param(3u), 0.0, 1.0);
    let saturation = f_param(4u);
    let gain = f_param(5u);
    let map_mode = u32(f_param(7u) + 0.5);
    let map_amount = clamp(f_param(8u), 0.0, 1.0);

    var cs = RING_COS;
    var sn = RING_SIN;
    let r = blur / max(state.resolution.xy, vec2<f32>(1.0));
    let c = fx_in(uv);
    let c_enc = sqrt(max(c.rgb, vec3<f32>(0.0)));
    let l0 = dot(c_enc, LUMA);

    var sum = c_enc;
    var total = 1.0;
    var a1 = 0.0;
    var a2 = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let d = vec2<f32>(cs[i], sn[i]);
        let e1 = sqrt(max(tap(uv + d * r * 0.6).rgb, vec3<f32>(0.0)));
        let e2 = sqrt(max(tap(uv + vec2<f32>(d.x * 0.9239 - d.y * 0.3827, d.x * 0.3827 + d.y * 0.9239) * r * 1.3).rgb,
                          vec3<f32>(0.0)));
        let l1 = dot(e1, LUMA);
        let l2 = dot(e2, LUMA);
        a1 += l1;
        a2 += l2;
        // range weight: a tap across an edge barely counts
        let w1 = exp(-(l1 - l0) * (l1 - l0) * 60.0);
        let w2 = exp(-(l2 - l0) * (l2 - l0) * 60.0) * 0.7;
        sum += e1 * w1 + e2 * w2;
        total += w1 + w2;
    }
    let enc = sum / total;
    let x = dot(enc, LUMA);
    a1 /= 8.0;
    a2 /= 8.0;
    let dog = mix(l0, a1, 0.7) - mix(a1, a2, 0.75);

    let dq = 1.0 / (bands - 1.0);
    let qn = floor(x / dq + 0.5) * dq;
    let q = max(qn + 0.5 * dq * tanh(softness * (x - qn) / dq), 0.0);

    var col = enc * (q / max(x, 1e-3));
    col = mix(vec3<f32>(q), col, saturation);
    let edge = smoothstep(0.012, 0.05, -dog);
    col *= 1.0 - outline * edge;
    let lin = max(col, vec3<f32>(0.0));
    var out = vec4<f32>(lin * lin, c.a) * (mask * gain);
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(6u) + 0.5), uv, 0.0);
        if (map_mode == 2u) {
            let ink = 1.0 - f * map_amount;
            out = vec4<f32>(out.rgb * (ink * ink), out.a);
        }
        out *= map_gate(map_mode, f, map_amount);
    }
    return out;
}
