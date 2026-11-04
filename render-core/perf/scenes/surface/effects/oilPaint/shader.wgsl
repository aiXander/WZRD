// oilPaint — a one-pass anisotropic Kuwahara.
// Library footage effect, the heaviest of them: a few layers, not many. Audio: drive `radius`.
//
// Each pixel looks at 8 overlapping sectors and takes the mean of the calm
// ones, weighted 1 / (1 + (s sd)^8) (Papari's generalized filter): smooth
// regions blur, edges are never crossed. Kyprianidis' full filter squeezes the
// kernel along a smoothed structure tensor; here a wide gradient stands in for
// it, so strokes follow the forms at 4 extra taps. 29 taps in all.
// Surface (`map`, `map_mode`, `map_amount`), one read only while the fader is
// up: Mask / Reveal gate the paint; Size sets the brush locally (a third to three times
// `radius`: broad strokes on the field, fine detail off it); Flow reads
// `surface_flow` instead and lays the strokes along the wall's grain.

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

// x^c / (x^c + (1-x)^c): contrast that keeps 0 at 0 and 1 at 1. The pre-lift puts
// the pivot at 0.38, not 0.5: footage sits low and would otherwise crush.
fn scurve(x0: f32, c: f32) -> f32 {
    let x = pow(clamp(x0, 0.0, 1.0), 0.72);
    let p = pow(x, c);
    let q = pow(1.0 - x, c);
    return p / max(p + q, 1e-4);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    var radius = max(f_param(0u), 0.5);
    let sharpness = f_param(1u);
    let flow = clamp(f_param(2u), 0.0, 1.0);
    let saturation = f_param(3u);
    let contrast = max(f_param(4u), 0.2);
    let gain = f_param(5u);
    let map_mode = round(f_param(7u));
    let amount = clamp(f_param(8u), 0.0, 1.0);

    let px = 1.0 / max(state.resolution.xy, vec2<f32>(1.0));
    // Surface: one read while the fader is up.
    var lift = 1.0;
    var grain = vec4<f32>(0.0);    // Flow: (along.xy in pixels, weight, coherence)
    if (amount > 0.0) {
        let res = max(state.resolution.xy, vec2<f32>(1.0));
        if (map_mode < 1.5) {
            let f = conditioning_field(u32(f_param(6u)), uv, radius / res.y);
            lift = select(mix(1.0, f, amount), smoothstep(amount - 0.1, amount, f), map_mode > 0.5);
        } else if (map_mode < 2.5) {
            radius = radius * exp2(amount * 1.5 * (2.0 * conditioning_field(u32(f_param(6u)), uv, 2.0 * radius / res.y) - 1.0));
        } else {
            let fl = surface_flow(uv, 2.0 * radius / res.y);
            var fd = vec2<f32>(fl.x * res.x, fl.y * res.y);
            fd = select(vec2<f32>(1.0, 0.0), normalize(fd), dot(fd, fd) > 1e-12);
            grain = vec4<f32>(fd, amount * smoothstep(0.05, 0.35, fl.z), fl.z);
        }
    }
    let c = fx_in(uv);
    let c_enc = sqrt(max(c.rgb, vec3<f32>(0.0)));

    // Tangent frame from a wide gradient: along the edge, across the edge.
    let gx = dot(sqrt(max(tap(uv + vec2<f32>(radius, 0.0) * px).rgb, vec3<f32>(0.0))), LUMA)
           - dot(sqrt(max(tap(uv - vec2<f32>(radius, 0.0) * px).rgb, vec3<f32>(0.0))), LUMA);
    let gy = dot(sqrt(max(tap(uv + vec2<f32>(0.0, radius) * px).rgb, vec3<f32>(0.0))), LUMA)
           - dot(sqrt(max(tap(uv - vec2<f32>(0.0, radius) * px).rgb, vec3<f32>(0.0))), LUMA);
    let g = vec2<f32>(gx, gy);
    let glen = length(g);
    var across = select(vec2<f32>(1.0, 0.0), g / max(glen, 1e-4), glen > 1e-4);
    var along = vec2<f32>(-across.y, across.x);
    var stretch = 1.0 + flow * 1.6 * glen / (glen + 0.08);
    if (amount > 0.0 && map_mode > 2.5) {
        // Flow: turn the brush to the grain (its sign is arbitrary) and lengthen it with coherence
        let gd = select(-grain.xy, grain.xy, dot(grain.xy, along) >= 0.0);
        along = normalize(mix(along, gd, grain.z) + vec2<f32>(1e-5, 0.0));
        across = vec2<f32>(along.y, -along.x);
        stretch = mix(stretch, 1.0 + 2.6 * max(flow, 0.5) * grain.w, grain.z);
    }

    var sum = vec3<f32>(0.0);
    var total = 0.0;
    var alpha = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let a = f32(i) * 0.7853982;
        var m = c_enc;
        var l0 = dot(c_enc, LUMA);
        var m2 = l0 * l0;
        var sect_a = c.a;
        for (var j = 0; j < 3; j = j + 1) {
            // 3 taps in the sector: one inside, two out at its corners
            let fa = a + (f32(j) - 1.0) * 0.32;
            let rr = radius * select(1.0, 0.55, j == 1);
            let o = vec2<f32>(cos(fa), sin(fa)) * rr;
            let d = (along * o.x * stretch + across * o.y / stretch) * px;
            let t = tap(uv + d);
            let e = sqrt(max(t.rgb, vec3<f32>(0.0)));
            let l = dot(e, LUMA);
            m += e;
            l0 += l;
            m2 += l * l;
            sect_a += t.a;
        }
        let mean_l = l0 * 0.25;
        let sd = sqrt(max(m2 * 0.25 - mean_l * mean_l, 0.0)) * sharpness;
        let s2 = sd * sd;
        let s4 = s2 * s2;
        let w = 1.0 / (1.0 + s4 * s4);
        sum += m * 0.25 * w;
        alpha += sect_a * 0.25 * w;
        total += w;
    }
    let enc = sum / max(total, 1e-5);
    let a_out = alpha / max(total, 1e-5);
    let l = dot(enc, LUMA);
    let y = scurve(l, contrast);
    let col = mix(vec3<f32>(y), enc * (y / max(l, 1e-3)), saturation);
    let lin = max(col, vec3<f32>(0.0));
    if (amount > 0.0) { return vec4<f32>(lin * lin, a_out) * (mask * gain * lift); }
    return vec4<f32>(lin * lin, a_out) * (mask * gain);
}
