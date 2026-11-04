// filmGrade — the first thing to reach for on flat, plastic AI footage.
// Library footage effect. Audio: drive `halation`.
//
// Grades in a gamma-2 encoding: black point, film S-curve on luma (hue kept by
// rescaling), highlights desaturate the way film does, split tone multiplies
// so black stays zero light. Halation is the red glow film gets round bright
// sources; grain multiplies, so it never lifts the floor.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Tint lets the map pick the split tone (black → shadows colour, white →
// highlights colour, toward full `split`), so the wall's materials grade
// apart; Grain adds up to 1 of grain where the map is white (film texture
// along the wall's lines on `lineart_xdog`). Both act on the graded light as
// a factor, so the grade itself runs exactly as without the map.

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

const TAU: f32 = 6.2831853;
const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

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

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let crush = f_param(0u);
    let contrast = max(f_param(1u), 0.2);
    let saturation = f_param(2u);
    let split = clamp(f_param(3u), 0.0, 1.0);
    let halation = f_param(4u);
    let grain = f_param(5u);
    let gain = f_param(6u);
    let shadows = c_param(0u).rgb;
    let highlights = c_param(1u).rgb;
    let map_mode = u32(f_param(8u) + 0.5);
    let map_amount = clamp(f_param(9u), 0.0, 1.0);

    let c = fx_in(uv);
    let enc = sqrt(max(c.rgb / max(c.a, 1e-4), vec3<f32>(0.0)));
    let l = dot(enc, LUMA);
    let y = scurve((l - crush) / max(1.0 - crush, 1e-3), contrast);
    var col = enc * (y / max(l, 1e-3));
    col = mix(vec3<f32>(y), col, saturation * (1.0 - 0.5 * y * y * y));
    let tone = mix(shadows / max(max(shadows.r, max(shadows.g, shadows.b)), 1e-3),
                   highlights / max(max(highlights.r, max(highlights.g, highlights.b)), 1e-3),
                   smoothstep(0.15, 0.75, y));
    col *= mix(vec3<f32>(1.0), tone, split);
    var lin = col * col;

    if (halation > 0.0) {
        // 12 taps on a golden-angle spiral: only what's bright spills.
        let r = 26.0 / max(state.resolution.xy, vec2<f32>(1.0));
        var spill = 0.0;
        for (var i = 0; i < 12; i = i + 1) {
            let k = f32(i) + 0.5;
            let a = k * 2.3999632;
            let t = tap(uv + vec2<f32>(cos(a), sin(a)) * r * sqrt(k / 12.0));
            spill += max(dot(t.rgb, LUMA) - 0.45, 0.0);
        }
        lin += vec3<f32>(1.0, 0.28, 0.08) * spill / 12.0 * halation * 1.6;
    }

    if (grain > 0.0) {
        let frame = floor((state.time % 600.0) * 24.0);
        let n = hash22(floor(uv * state.resolution.xy / 2.0) + vec2<f32>(frame * 7.0, frame * 13.0)).x - 0.5;
        lin *= 1.0 + n * grain * (1.4 - y);
    }
    var out = vec4<f32>(max(lin, vec3<f32>(0.0)) * c.a, c.a) * (mask * gain);
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(7u) + 0.5), uv, 0.0);
        let sh = shadows / max(max(shadows.r, max(shadows.g, shadows.b)), 1e-3);
        let hi = highlights / max(max(highlights.r, max(highlights.g, highlights.b)), 1e-3);
        let y0 = scurve((l - crush) / max(1.0 - crush, 1e-3), contrast);
        if (map_mode == 2u) {
            // Re-tone: swap the split factor the grade used for the map's (squared: light).
            let was = mix(vec3<f32>(1.0), mix(sh, hi, smoothstep(0.15, 0.75, y0)), split);
            let now = mix(vec3<f32>(1.0), mix(sh, hi, mix(smoothstep(0.15, 0.75, y0), f, map_amount)),
                          mix(split, 1.0, map_amount));
            let k = now / max(was, vec3<f32>(1e-3));
            out = vec4<f32>(out.rgb * k * k, out.a);
        } else if (map_mode == 3u) {
            // The same grain cells, a second factor (multiplies, so black stays black).
            let frame = floor((state.time % 600.0) * 24.0);
            let n = hash22(floor(uv * state.resolution.xy / 2.0) + vec2<f32>(frame * 7.0, frame * 13.0)).x - 0.5;
            out = vec4<f32>(out.rgb * max(1.0 + n * f * map_amount * (1.4 - y0), 0.0), out.a);
        }
        out *= map_gate(map_mode, f, map_amount);
    }
    return out;
}
