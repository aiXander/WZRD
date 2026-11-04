// chalk — the clip redrawn in chalk on a blackboard (the wall is the board).
// Library footage effect. Audio: drive `hatch`.
//
// Two blurs give a difference of Gaussians: its dark side becomes the outline
// (one line, not a double). Tone becomes up to three families of hatch strokes,
// a fixed line screen per angle that only switches on as the blurred brightness
// passes its threshold, so clip boil breathes the strokes instead of moving them.
// Each stroke is cut into dashes of its own length and pressure, wobbles on a
// static low-frequency field, and is broken by chalk grain (paper tooth × dust).
// `boil` re-rolls grain and wobble a few times a second: animated chalk
// (integrated, so riding it never skips through a burst of re-rolls).
// Surface (`map`, `map_mode`, `map_amount`), one read only while the fader is
// up: Mask / Reveal gate the drawing; Trace draws the map's lines as chalk
// outlines (the wall's own drawing: pick lineart or edges), Shade hatches the
// map's tones (pick surface_soft: the building drawn in chalk), both where the
// clip gives light (black stays black).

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

// x^c / (x^c + (1-x)^c), pivot lifted to ~0.38: footage sits low.
fn scurve(x0: f32, c: f32) -> f32 {
    let x = pow(clamp(x0, 0.0, 1.0), 0.72);
    let p = pow(x, c);
    let q = pow(1.0 - x, c);
    return p / max(p + q, 1e-4);
}

fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(floor(cell))))) * 2.3283064e-10;
}

// Value noise, one hash per corner (4 pcg calls).
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash22(i).x;
    let b = hash22(i + vec2<f32>(1.0, 0.0)).x;
    let c = hash22(i + vec2<f32>(0.0, 1.0)).x;
    let d = hash22(i + vec2<f32>(1.0, 1.0)).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

const RING_COS = array<f32, 6>(1.0, 0.5, -0.5, -1.0, -0.5, 0.5);
const RING_SIN = array<f32, 6>(0.0, 0.8660, 0.8660, 0.0, -0.8660, -0.8660);

// One hatch family: stroke coverage 0..1 at pixel p (pixels), for tone v.
// Lines run along `ang`; each line is cut into dashes of hashed length/offset,
// with a pressure that fades toward the dash ends.
fn hatch(p: vec2<f32>, ang: f32, spacing: f32, v: f32, on_at: f32, wob: f32, seed: f32) -> f32 {
    let dir = vec2<f32>(cos(ang), sin(ang));
    let nrm = vec2<f32>(-dir.y, dir.x);
    let along = dot(p, dir);
    let across = dot(p, nrm) / spacing + wob;
    let row = floor(across);
    let fy = across - row - 0.5;
    // dash layout along the row: length ~ 3..7 spacings, gaps between
    let dash_len = spacing * 5.0;
    let rh = hash22(vec2<f32>(row, seed));
    let s = along / dash_len + rh.x * 7.0;
    let di = floor(s);
    let dh = hash22(vec2<f32>(di + seed * 31.0, row));
    let fs = s - di;
    // each dash covers [g0, g1] of its slot, tilts a little on its own and
    // tapers at both ends like a stick of chalk lifted off the board
    let g0 = dh.x * 0.3;
    let g1 = 0.65 + dh.y * 0.35;
    let k = clamp((fs - g0) / max(g1 - g0, 1e-3), 0.0, 1.0);
    let inside = step(g0, fs) * step(fs, g1) * smoothstep(0.0, 0.18, k) * (1.0 - smoothstep(0.7, 1.0, k));
    let tilt = (dh.y - 0.5) * 0.9 * (k - 0.5) + (dh.x - 0.5) * 0.25;
    // stroke switches on with tone above its threshold; width grows with it
    let t = clamp((v - on_at) / max(1.0 - on_at, 1e-3), 0.0, 1.0);
    let half_w = (0.14 + 0.28 * t) * (0.6 + 0.4 * sin(3.14159 * k));
    let line = 1.0 - smoothstep(half_w - 0.08, half_w + 0.05, abs(fy + tilt));
    // this dash only draws where the tone is above its own (hashed) start
    let gate = smoothstep(0.0, 0.1, t - dh.y * 0.15);
    return line * inside * gate * (0.55 + 0.45 * dh.x);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let spacing = max(f_param(0u), 2.0);
    let radius = max(f_param(1u), 0.5);
    let outline = f_param(2u);
    let hatch_amt = f_param(3u);
    let contrast = max(f_param(4u), 0.2);
    let blacks = f_param(5u);
    let wobble = f_param(6u);
    let grain = clamp(f_param(7u), 0.0, 1.0);
    let boil = f_param(8u);
    let mode = round(f_param(9u));
    let sat = clamp(f_param(10u), 0.0, 1.0);
    let angle = f_param(11u);
    let gain = f_param(12u);
    let map_mode = round(f_param(14u));
    let amount = clamp(f_param(15u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;
    let r = radius / res;
    // 13 taps: centre + two 6-tap rings (outer turned 30°)
    var cs = RING_COS;
    var sn = RING_SIN;
    let c = tap(uv);
    var a1 = 0.0;
    var a2 = 0.0;
    var body = c.rgb;
    for (var i = 0; i < 6; i = i + 1) {
        let d = vec2<f32>(cs[i], sn[i]);
        let t1 = tap(uv + d * r);
        let t2 = tap(uv + vec2<f32>(d.x * 0.8660 - d.y * 0.5, d.x * 0.5 + d.y * 0.8660) * r * 2.0);
        a1 += sqrt(max(dot(t1.rgb, LUMA), 0.0));
        a2 += sqrt(max(dot(t2.rgb, LUMA), 0.0));
        body += t1.rgb;
    }
    a1 /= 6.0;
    a2 /= 6.0;
    let l0 = sqrt(max(dot(c.rgb, LUMA), 0.0));
    let g1 = mix(l0, a1, 0.6);
    let g2 = mix(a1, a2, 0.7);
    let dog = g1 - g2;
    let v = scurve((g1 - blacks) / max(1.0 - blacks, 1e-3), contrast);

    // Surface: one read while the fader is up.
    var lift = 1.0;     // Mask / Reveal
    var drawn = 0.0;    // Trace: the map's lines as outline
    var vh = v;         // Shade: the tone the hatching draws
    if (amount > 0.0) {
        let id = u32(f_param(13u));
        if (map_mode < 1.5) {
            let f = conditioning_field(id, uv, spacing / res.y);
            lift = select(mix(1.0, f, amount), smoothstep(amount - 0.1, amount, f), map_mode > 0.5);
        } else if (map_mode < 2.5) {
            drawn = amount * smoothstep(0.15, 0.6, conditioning_field(id, uv, 1.0 / res.y)) * smoothstep(0.02, 0.1, a2);
        } else {
            vh = max(v, amount * conditioning_field(id, uv, 2.0 * spacing / res.y) * smoothstep(0.02, 0.1, a2));
        }
    }

    // hand: a slow re-roll epoch for grain and wobble
    let epoch = floor(i_param(8u));
    let ep = vec2<f32>(epoch * 13.0, epoch * 7.0);

    // static low-frequency wobble so lines are drawn by hand, not ruled
    let wob = (vnoise(p / (spacing * 9.0) + ep) - 0.5) * wobble;

    // tone: up to three hatch families
    let base = angle * TAU;
    let h1 = hatch(p, base, spacing, vh, 0.04, wob, 1.0 + epoch);
    let h2 = hatch(p, base + 1.15, spacing * 1.1, vh, 0.32, wob * 1.3, 2.0 + epoch);
    let h3 = hatch(p, base - 0.62, spacing * 0.95, vh, 0.6, -wob, 3.0 + epoch);
    let hat = clamp(max(h1, max(h2, h3)), 0.0, 1.0) * hatch_amt;

    // outline: the dark side of an edge, a firm stroke
    var edge = clamp(tanh(10.0 * (-dog * 12.0 * outline - 0.4)), 0.0, 1.0) * smoothstep(0.02, 0.1, a2);
    if (amount > 0.0) { edge = max(edge, drawn * min(outline, 1.0)); }

    // chalk grain: paper tooth (coarse) × dust (per pixel); it breaks each stroke
    let tooth = vnoise(p / 2.6 + ep * 3.0);
    let dust = hash22(p + ep * 5.0 + vec2<f32>(91.0, 17.0)).x;
    let g = mix(1.0, smoothstep(0.25, 0.75, tooth * 0.6 + dust * 0.55), grain);
    let edge_g = edge * mix(1.0, smoothstep(0.15, 0.6, tooth * 0.5 + dust * 0.6), grain);

    // colours: 0 white chalk, 1 the clip's hue (low saturation), 2 two chalks
    let ca = c_param(0u).rgb;
    let cb = c_param(1u).rgb;
    let a_col = ca * ca;
    let b_col = cb * cb;
    // brighter strokes carry more of the clip's colour, the way pastel builds up
    let clip_col = mix(vec3<f32>(1.0), hue_of(body / 7.0), sat * (0.5 + 0.8 * v));
    var hatch_col = a_col;
    var edge_col = a_col;
    if (mode > 0.5 && mode < 1.5) {
        hatch_col = a_col * clip_col;
        edge_col = a_col * clip_col;
    } else if (mode > 1.5) {
        // tone strokes in chalk B; the brightest family and the outlines in A
        hatch_col = mix(b_col, a_col, step(0.5, h3));
        edge_col = a_col;
    }
    // the brightest tones are rubbed in flat: a smudge of chalk dust, not more lines
    let smudge = smoothstep(0.85, 1.0, v) * hatch_amt * 0.6;
    let hl = max(hat, smudge) * g;
    // chalk over chalk doesn't add up: the stronger mark wins (a sum clips red first and goes green)
    let col = max(max(hatch_col * hl, edge_col * edge_g), vec3<f32>(0.0));
    let alpha = clamp(max(hl, edge_g), 0.0, 1.0);
    if (amount > 0.0) { return vec4<f32>(col, alpha) * (mask * gain * lift); }
    return vec4<f32>(col, alpha) * (mask * gain);
}
