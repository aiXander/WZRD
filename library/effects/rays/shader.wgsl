// rays — light shafts out of the clip's bright parts.
// Library footage effect. Audio: drive `amount`.
//
// Screen-space light scattering: each pixel walks 14 taps toward a light point
// (or upstream along one direction) and adds up only what is over `threshold`, so
// only real light sources cast shafts and black stays black. A per-pixel static
// jitter turns the tap steps into grain; an angular noise breaks the glow into
// separate beams, and sparse motes drift through them, lit by the shaft they sit in.
// `drift` is integrated: riding it never jumps the motes.
// Surface (f_param 16–18, the map trio): Mask or Reveal the light by the picked map;
// Source makes the map's white cast shafts of its own (lit windows, the wall's lines
// throw light the same way as the clip's sources): three blurred reads along the
// march, jittered like the taps, so they smear into one grainy shaft.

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
const TAU: f32 = 6.2831853;
const TAPS: i32 = 14;

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell + vec2<f32>(8192.0))))) * 2.3283064e-10;
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i).x, hash22(i + vec2<f32>(1.0, 0.0)).x, u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)).x, hash22(i + vec2<f32>(1.0, 1.0)).x, u.x), u.y);
}

// Roll highlights toward white instead of clipping; below the knee untouched.
// Roll off by the brightest channel, so hue holds: a per-channel knee clips red
// first on orange light and the shafts drift yellow-green. Very hot light still
// whitens a little, the way it does on stone.
fn knee(c: vec3<f32>) -> vec3<f32> {
    let k = 0.7;
    let m = max(c.r, max(c.g, c.b));
    if (m <= k) { return c; }
    let mk = k + (1.0 - k) * (1.0 - exp(-(m - k) / (1.0 - k)));
    let scaled = c * (mk / m);
    return mix(scaled, vec3<f32>(mk), 0.25 * smoothstep(1.0, 3.0, m));
}

// ── The surface-map trio: f_param 16 map (catalog index), 17 mode, 18 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_SOURCE: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(16u) + 0.5), uv, blur);
}

// The effect with the map acting (amount > 0): `effect` below stays the original
// line for line, so amount 0 compiles to the same arithmetic, bit for bit.
fn effect_mapped(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let mode = u32(f_param(0u) + 0.5);
    let point = vec2<f32>(f_param(1u), f_param(2u));
    let angle = f_param(3u) * TAU;
    let reach = clamp(f_param(4u), 0.0, 1.0);
    let threshold = clamp(f_param(5u), 0.0, 0.95);
    let falloff = clamp(f_param(6u), 0.25, 8.0);
    let amount = f_param(7u);
    let beams = clamp(f_param(8u), 0.0, 1.0);
    let beam_count = max(f_param(9u), 1.0);
    let motes = clamp(f_param(10u), 0.0, 1.0);
    let drift = f_param(11u);
    let grain = clamp(f_param(12u), 0.0, 1.0);
    let keep = clamp(f_param(13u), 0.0, 1.0);
    let tint_mix = clamp(f_param(14u), 0.0, 1.0);
    let gain = f_param(15u);
    let tint = c_param(0u).rgb * c_param(0u).rgb;

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let lo = box_lo();
    let hi = box_hi();
    let px = uv * res;
    let t = state.time % 600.0;

    // Where the light comes from, and the march step: a fixed length (`length` ×
    // half the canvas height), so shafts keep their reach however far the point is.
    var light = lo + point * (hi - lo);
    if (mode == 2u) { light = region_centroid(); }
    let rel = (uv - light) * res;
    var dir = -rel / max(length(rel), 1e-3);
    // Across-beam coordinate: angle around the light, or position across the direction.
    var across = (atan2(rel.y, rel.x) / TAU + 0.5) * beam_count;
    if (mode == 0u) {
        // Upstream: a pixel is lit by sources behind it, so shafts run along `angle`.
        let a = vec2<f32>(cos(angle), sin(angle));
        dir = -a;
        across = dot(px, vec2<f32>(-a.y, a.x)) / res.y * beam_count * 0.25;
    }
    let stp = dir * (reach * 0.5 * res.y / f32(TAPS)) / res;

    // Static per-pixel jitter: the tap steps become a fine dust grain, not bands.
    let jit = 0.5 + (hash22(floor(px)).x - 0.5) * grain;
    // Weight (1 - k)^falloff: a shaft fades smoothly to nothing at its far end
    // instead of stopping where the taps run out.
    var acc = vec3<f32>(0.0);
    for (var i = 0; i < TAPS; i = i + 1) {
        let k = (f32(i) + jit) / f32(TAPS);
        let s = tap(uv + stp * (f32(i) + jit)).rgb;
        let l = sqrt(max(dot(s, LUMA), 0.0));
        let e = max(l - threshold, 0.0) / (1.0 - threshold);
        acc += s * (e * pow(1.0 - k, falloff));
    }
    var rays = acc * (amount * (falloff + 1.0) / f32(TAPS));
    // The map: one read (Mask, Reveal) or three along the march (Source), none at amount 0.
    let sm_mode = u32(f_param(17u) + 0.5);
    let sm_amt = clamp(f_param(18u), 0.0, 1.0);
    var sm_k = 1.0;
    var wall_rays = vec3<f32>(0.0);
    if (sm_amt > 0.0) {
        if (sm_mode == M_SOURCE) {
            // Three reads a third of the reach apart, jittered like the taps; wider the
            // further upstream (a shaft spreads as it leaves its source).
            let k0 = jit / 3.0;
            let k1 = (1.0 + jit) / 3.0;
            let k2 = (2.0 + jit) / 3.0;
            // Only the map's strong white throws light (a lit window, a thick line), not
            // every speck: a threshold after the blur, like the clip's own.
            let f0 = smoothstep(0.4, 0.9, sm_field(uv + stp * (f32(TAPS) * k0), 0.003 + k0 * reach * 0.03));
            let f1 = smoothstep(0.4, 0.9, sm_field(uv + stp * (f32(TAPS) * k1), 0.003 + k1 * reach * 0.03));
            let f2 = smoothstep(0.4, 0.9, sm_field(uv + stp * (f32(TAPS) * k2), 0.003 + k2 * reach * 0.03));
            let wall = f0 * pow(1.0 - k0, falloff) + f1 * pow(1.0 - k1, falloff) + f2 * pow(1.0 - k2, falloff);
            let warm = mix(vec3<f32>(1.0, 0.86, 0.66), tint / max(max(tint.r, max(tint.g, tint.b)), 1e-3), tint_mix);
            // 0.12, threshold 0.4: on a dense façade (fey's line art) 0.2 / 0.2 lit 55 % of the canvas.
            wall_rays = warm * wall * (amount * (falloff + 1.0) / 3.0) * 0.12 * sm_amt;
        } else {
            let f = sm_field(uv, 0.002);
            sm_k = select(mix(1.0, f, sm_amt), smoothstep(sm_amt - 0.1, sm_amt, f), sm_mode == M_REVEAL);
        }
    }

    // Beams: the glow broken up by a slow noise around the light.
    let n = vnoise(vec2<f32>(across, t * 0.07)) * 0.65 + vnoise(vec2<f32>(across * 2.7 + 13.0, t * 0.11)) * 0.35;
    let beam_k = mix(1.0, smoothstep(0.25, 0.8, n) * 1.8, beams);
    rays *= beam_k;

    // Motes: sparse specks drifting up through the shafts, each its own twinkle.
    // ∫ drift dt (descriptor `integrate`): riding `drift` never jumps the motes.
    let mp = px / 9.0 + vec2<f32>(0.0, i_param(11u) * 3.0);
    let cell = floor(mp);
    let h = hash22(cell);
    let d = length(mp - cell - (vec2<f32>(0.2) + 0.6 * h));
    let tw = 0.5 + 0.5 * sin(t * (1.0 + 2.0 * h.y) + TAU * h.x);
    let mote = select(0.0, (1.0 - smoothstep(0.02, 0.11, d)) * tw, h.y < 0.18);
    rays *= 1.0 + motes * mote * 6.0;
    if (sm_amt > 0.0) {
        // Source: the wall's shafts get the same beams and motes, added before the colour.
        rays += wall_rays * beam_k * (1.0 + motes * mote * 6.0);
    }

    // Scattered light keeps its source's colour, a little richer (averaging greys it).
    let grey = vec3<f32>(dot(rays, LUMA));
    rays = max(mix(grey, rays, 1.2), vec3<f32>(0.0));
    rays = mix(rays, grey * tint * 3.0, tint_mix);

    let c = fx_in(uv);
    let col = knee(max(c.rgb * keep + rays, vec3<f32>(0.0)));
    var out = vec4<f32>(col, max(max(col.r, max(col.g, col.b)), c.a * keep)) * (mask * gain);
    if (sm_amt > 0.0) {
        out *= sm_k;
    }
    return out;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (f_param(18u) > 0.0) { return effect_mapped(uv, mask); }
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let mode = u32(f_param(0u) + 0.5);
    let point = vec2<f32>(f_param(1u), f_param(2u));
    let angle = f_param(3u) * TAU;
    let reach = clamp(f_param(4u), 0.0, 1.0);
    let threshold = clamp(f_param(5u), 0.0, 0.95);
    let falloff = clamp(f_param(6u), 0.25, 8.0);
    let amount = f_param(7u);
    let beams = clamp(f_param(8u), 0.0, 1.0);
    let beam_count = max(f_param(9u), 1.0);
    let motes = clamp(f_param(10u), 0.0, 1.0);
    let drift = f_param(11u);
    let grain = clamp(f_param(12u), 0.0, 1.0);
    let keep = clamp(f_param(13u), 0.0, 1.0);
    let tint_mix = clamp(f_param(14u), 0.0, 1.0);
    let gain = f_param(15u);
    let tint = c_param(0u).rgb * c_param(0u).rgb;

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let lo = box_lo();
    let hi = box_hi();
    let px = uv * res;
    let t = state.time % 600.0;

    // Where the light comes from, and the march step: a fixed length (`length` ×
    // half the canvas height), so shafts keep their reach however far the point is.
    var light = lo + point * (hi - lo);
    if (mode == 2u) { light = region_centroid(); }
    let rel = (uv - light) * res;
    var dir = -rel / max(length(rel), 1e-3);
    // Across-beam coordinate: angle around the light, or position across the direction.
    var across = (atan2(rel.y, rel.x) / TAU + 0.5) * beam_count;
    if (mode == 0u) {
        // Upstream: a pixel is lit by sources behind it, so shafts run along `angle`.
        let a = vec2<f32>(cos(angle), sin(angle));
        dir = -a;
        across = dot(px, vec2<f32>(-a.y, a.x)) / res.y * beam_count * 0.25;
    }
    let stp = dir * (reach * 0.5 * res.y / f32(TAPS)) / res;

    // Static per-pixel jitter: the tap steps become a fine dust grain, not bands.
    let jit = 0.5 + (hash22(floor(px)).x - 0.5) * grain;
    // Weight (1 - k)^falloff: a shaft fades smoothly to nothing at its far end
    // instead of stopping where the taps run out.
    var acc = vec3<f32>(0.0);
    for (var i = 0; i < TAPS; i = i + 1) {
        let k = (f32(i) + jit) / f32(TAPS);
        let s = tap(uv + stp * (f32(i) + jit)).rgb;
        let l = sqrt(max(dot(s, LUMA), 0.0));
        let e = max(l - threshold, 0.0) / (1.0 - threshold);
        acc += s * (e * pow(1.0 - k, falloff));
    }
    var rays = acc * (amount * (falloff + 1.0) / f32(TAPS));

    // Beams: the glow broken up by a slow noise around the light.
    let n = vnoise(vec2<f32>(across, t * 0.07)) * 0.65 + vnoise(vec2<f32>(across * 2.7 + 13.0, t * 0.11)) * 0.35;
    rays *= mix(1.0, smoothstep(0.25, 0.8, n) * 1.8, beams);

    // Motes: sparse specks drifting up through the shafts, each its own twinkle.
    // ∫ drift dt (descriptor `integrate`): riding `drift` never jumps the motes.
    let mp = px / 9.0 + vec2<f32>(0.0, i_param(11u) * 3.0);
    let cell = floor(mp);
    let h = hash22(cell);
    let d = length(mp - cell - (vec2<f32>(0.2) + 0.6 * h));
    let tw = 0.5 + 0.5 * sin(t * (1.0 + 2.0 * h.y) + TAU * h.x);
    let mote = select(0.0, (1.0 - smoothstep(0.02, 0.11, d)) * tw, h.y < 0.18);
    rays *= 1.0 + motes * mote * 6.0;

    // Scattered light keeps its source's colour, a little richer (averaging greys it).
    let grey = vec3<f32>(dot(rays, LUMA));
    rays = max(mix(grey, rays, 1.2), vec3<f32>(0.0));
    rays = mix(rays, grey * tint * 3.0, tint_mix);

    let c = fx_in(uv);
    let col = knee(max(c.rgb * keep + rays, vec3<f32>(0.0)));
    return vec4<f32>(col, max(max(col.r, max(col.g, col.b)), c.a * keep)) * (mask * gain);
}
