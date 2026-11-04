// crossStitch — the clip embroidered in threads of light.
// Library footage effect. Audio: drive `coverage` (or `size`, which re-grids the stitches).
//
// A grid of cross stitches. Each cell takes one colour, a small blur at its
// centre, optionally pulled to a few thread colours; its tone decides how much
// is stitched: nothing on black, a half stitch (/) when dim, the full cross
// when bright. Each strand is a rounded thread with a cylinder sheen and a
// twist of fibres, the top strand (\) laid over the bottom one, with dark gaps
// at the cell corners where the cloth's holes are. Cells are fixed, so boil
// only nudges a cell's colour, and a stitch appears or leaves as a whole.
// Surface (`map`, `map_mode`, `map_amount`): one map read per cell, at its
// centre, only while the fader is up, so whole stitches answer the wall:
// Mask dims them, Reveal unpicks the cells on the map's dark parts first,
// Coverage stitches fuller crosses on the field and fewer off it (black stays
// unstitched).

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

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    let c = vec2<i32>(cell) + vec2<i32>(32768);
    return vec2<f32>(pcg2d(vec2<u32>(c))) * 2.3283064e-10;
}

// The colour at full brightness, so a dim stitch still shows its hue.
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

// One strand from corner a to corner b of the cell (cell units): coverage with
// a pixel-wide edge, and its shading (sheen across, fibre twist along).
fn strand(q: vec2<f32>, a: vec2<f32>, b: vec2<f32>, wid: f32, aa: f32, twist: f32) -> vec2<f32> {
    let ab = b - a;
    let l = length(ab);
    let dir = ab / l;
    let along = clamp(dot(q - a, dir), 0.0, l);
    let off = q - (a + dir * along);
    let d = length(off);
    // a stitch is plump in the middle and pinched where it enters the cloth
    let w = wid * (0.5 + 0.5 * sqrt(sin(3.14159265 * along / l)));
    let cov = clamp((w - d) / aa + 0.5, 0.0, 1.0);
    let across = clamp(dot(q - a, vec2<f32>(-dir.y, dir.x)) / max(w, 1e-4), -1.0, 1.0);   // -1..1 over the thread
    let round = sqrt(max(1.0 - across * across, 0.0));
    // fibres wound around the thread: stripes slanted against it
    let fib = 0.5 + 0.5 * sin((dot(q - a, dir) / max(wid, 0.02) * 1.1 + across * 1.3) * 3.14159265 + twist);
    let shade = round * (0.55 + 0.45 * fib);
    return vec2<f32>(cov, shade);
}

// Snap a colour to a floss box: hue to 12 steps, saturation to 3, in an
// opponent space over sqrt (perceptual-ish) values, so hues stay themselves.
fn floss_of(c: vec3<f32>) -> vec3<f32> {
    let v = sqrt(max(c, vec3<f32>(0.0)));
    let m = (v.r + v.g + v.b) / 3.0;
    let o = vec2<f32>(v.r - 0.5 * (v.g + v.b), 0.8660254 * (v.g - v.b));
    let len = length(o);
    if (len < 0.08) { return vec3<f32>(1.0); }
    let step_a = 6.2831853 / 12.0;
    let ang = round(atan2(o.y, o.x) / step_a) * step_a;
    let lq = max(round(len / 0.3), 1.0) * 0.3;
    let oq = vec2<f32>(cos(ang), sin(ang)) * lq;
    let rgb = vec3<f32>(m + 0.6666667 * oq.x,
                        m - oq.x / 3.0 + oq.y / 1.7320508,
                        m - oq.x / 3.0 - oq.y / 1.7320508);
    let q = max(rgb, vec3<f32>(0.0));
    return hue_of(q * q);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let size = max(f_param(0u), 4.0);
    let coverage = clamp(f_param(1u), 0.0, 1.0);
    let thread = clamp(f_param(2u), 0.05, 0.5);
    let gap = clamp(f_param(3u), 0.0, 0.4);
    let floss = f_param(4u);
    let sheen = clamp(f_param(5u), 0.0, 1.0);
    let wobble = clamp(f_param(6u), 0.0, 1.0);
    let blacks = clamp(f_param(7u), 0.0, 0.9);
    let colour = clamp(f_param(8u), 0.0, 1.0);
    let gain = f_param(9u);
    let map_mode = round(f_param(11u));
    let amount = clamp(f_param(12u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res / size;
    let cell = floor(p);
    let q = p - cell;
    // the cell's colour: its centre and four taps a third of a cell out
    let cuv = (cell + 0.5) * size / res;
    let r = vec2<f32>(size * 0.3) / res;
    let rgb = max((fx_in(clamp(cuv, box_lo(), box_hi())).rgb * 2.0
             + tap(cuv + vec2<f32>(r.x, r.y)).rgb + tap(cuv + vec2<f32>(-r.x, r.y)).rgb
             + tap(cuv + vec2<f32>(r.x, -r.y)).rgb + tap(cuv + vec2<f32>(-r.x, -r.y)).rgb) / 6.0,
             vec3<f32>(0.0));
    let raw = sqrt(max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
    var tone = clamp((raw - blacks) / max(1.0 - blacks, 1e-3), 0.0, 1.0);
    if (tone <= 0.0) { return vec4<f32>(0.0); }

    // Surface: one read at the cell's centre while the fader is up.
    var lift = 1.0;
    if (amount > 0.0) {
        let f = conditioning_field(u32(f_param(10u)), cuv, 0.5 * size / res.y);
        if (map_mode > 1.5) {
            // as if `coverage` were the field here: the stitch thresholds sit ~0.45 lower per unit
            tone = clamp(tone + 0.45 * amount * (f - coverage), 1e-4, 1.0);
        } else {
            lift = select(mix(1.0, f, amount), smoothstep(amount - 0.1, amount, f), map_mode > 0.5);
        }
    }

    // how much is stitched: (/) from a low tone, (\) on top from a higher one
    let lo = 0.02 + 0.3 * (1.0 - coverage);
    let hi = lo + 0.18 + 0.25 * (1.0 - coverage);
    let under = smoothstep(lo, lo + 0.06, tone);
    let over = smoothstep(hi, hi + 0.06, tone);
    if (under <= 0.0) { return vec4<f32>(0.0); }

    // thread colour, optionally from a floss box: 12 hues × 3 strengths
    var hue = hue_of(rgb);
    if (floss > 0.5) {
        hue = floss_of(hue);
    }
    let tint = c_param(0u).rgb;
    hue = mix(tint * tint, hue, colour);

    let h = hash22(cell);
    let j = (h - 0.5) * 0.12 * wobble;          // a hand's unevenness, fixed per cell
    let m = gap;
    let aa = 1.0 / size;
    let wid = thread * 0.5;
    let s1 = strand(q, vec2<f32>(m, 1.0 - m) + j, vec2<f32>(1.0 - m, m) - j.yx, wid, aa, h.x * 6.28);
    let s2 = strand(q, vec2<f32>(m, m) + j.yx, vec2<f32>(1.0 - m, 1.0 - m) - j, wid, aa, h.y * 6.28);
    let c_under = s1.x * under;
    let c_over = s2.x * over;
    // the top strand hides the one beneath it, with a thin shadow line at its edge
    let shade = mix(s1.y, s2.y, c_over);
    let cov = c_under * (1.0 - c_over) + c_over;
    let shadow = 1.0 - 0.5 * c_under * clamp(1.0 - abs(s2.x - 0.5) * 2.0, 0.0, 1.0) * over;
    let level = 0.25 + 0.75 * tone;
    let lit = mix(1.0, 0.35 + 0.9 * shade, sheen);
    let col = max(hue * level * cov * lit * shadow, vec3<f32>(0.0));
    if (amount > 0.0) {
        let cl = col * lift;
        return vec4<f32>(cl, min(max(cl.r, max(cl.g, cl.b)), 1.0)) * (mask * gain);
    }
    return vec4<f32>(col, min(max(col.r, max(col.g, col.b)), 1.0)) * (mask * gain);
}
