// flowStrokes — the clip repainted in brush strokes that follow its forms.
// Library footage effect. Audio: drive `length`.
//
// Orientation: the gradient of the clip's brightness from two 4-tap crosses
// (the outer one turned 45° and wider), so it reads forms, not pixels; strokes
// run across the gradient, along the edges, and fall back to `angle` where the
// clip is flat. Strokes live in a grid of long thin cells laid out in that local
// frame, around an anchor so a rotation can't shear far-away cells; two anchor
// grids half a cell apart lay strokes over each other like paint, the upper one
// fading out toward its anchor's edge so no seam shows. Each stroke takes one
// colour, read at its own centre, so colour arrives in flat dabs; bristle
// striation runs along it and its ends taper. 8 orientation taps + 4 colour taps.
// `boil` is integrated: riding it changes the re-roll rate without a burst of re-rolls.
// Surface (f_param 11–13, the map trio): Mask or Reveal by the picked map; Follow
// turns the strokes along the map's contours instead of the clip's (paint laid along
// the wall's lines and shapes; the clip's own direction where the map is flat).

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

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn hash33(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(vec3<i32>(floor(p))))) * 2.3283064e-10;
}

fn lum(uv: vec2<f32>) -> f32 {
    return sqrt(max(dot(tap(uv).rgb, LUMA), 0.0));
}

struct Stroke {
    cover: f32,
    col: vec3<f32>,
};

// One anchor grid: the stroke (of two candidates along its length) that
// covers pixel p, if any. `a` = anchor (pixels), (u, w) = local frame.
fn stroke_layer(p: vec2<f32>, a: vec2<f32>, u: vec2<f32>, w: vec2<f32>, len: f32, wid: f32,
                anchor_id: vec2<f32>, seed: f32, bristles: f32, res: vec2<f32>) -> Stroke {
    var out: Stroke;
    out.cover = 0.0;
    out.col = vec3<f32>(0.0);
    let d = p - a;
    let q = vec2<f32>(dot(d, u), dot(d, w));
    // rows across, cells along; odd rows shifted half a cell (brick laying)
    let row = floor(q.y / wid);
    let shift = fract(row * 0.5) * len;
    let base = floor((q.x + shift) / len);
    let fx = (q.x + shift) / len - base;
    // the nearer neighbour along the stroke, whose stroke may reach this far
    let nb = select(base + 1.0, base - 1.0, fx < 0.5);
    for (var k = 0; k < 2; k = k + 1) {
        let cell = select(nb, base, k == 0);
        let h = hash33(vec3<f32>(cell + anchor_id.x * 97.0, row + anchor_id.y * 89.0, seed));
        // stroke centre (q space): jittered along, a little across; length 0.8..1.5 cells
        let cx = (cell + 0.5 + (h.x - 0.5) * 0.5) * len - shift;
        let cy = (row + 0.5 + (h.y - 0.5) * 0.25) * wid;
        let sl = len * (0.8 + 0.7 * h.z) * 0.5;
        let lx = (q.x - cx) / sl;          // -1..1 along
        let ly = (q.y - cy) / (wid * 0.8); // -1..1 across
        if (abs(lx) >= 1.0 || abs(ly) >= 1.0) { continue; }
        // a brush: full in the middle, tapering and drying at the ends
        let body = (1.0 - smoothstep(0.55, 1.0, abs(lx))) * (1.0 - smoothstep(0.8, 1.0, abs(ly) + 0.2 * lx * lx));
        // bristles: stripes along the stroke, broken a little near the tail
        let bi = floor((ly * 0.5 + 0.5) * bristles);
        let bh = hash33(vec3<f32>(bi, cell * 7.0 + row * 13.0, seed + 3.0));
        let dry = step(bh.y * 0.9, 1.0 - max(lx, 0.0) * 1.2);
        let bristle = (0.62 + 0.38 * bh.x) * mix(1.0, dry, 0.7);
        // impasto: the ridge catches light on one side, the other falls in its shadow,
        // and each stroke carries its own small shift in value (paint is never even)
        let ridge = 0.78 + 0.32 * (0.5 - 0.5 * ly) - 0.12 * ly * ly;
        let cov = body * bristle * ridge * (0.88 + 0.24 * h.y);
        if (cov > out.cover) {
            let centre = a + u * cx + w * cy;
            out.cover = cov;
            out.col = tap(centre / res).rgb;
        }
    }
    return out;
}

// ── The surface-map trio: f_param 11 map (catalog index), 12 mode, 13 amount ──
const M_MASK: u32 = 0u;
const M_FOLLOW: u32 = 1u;
const M_REVEAL: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(11u) + 0.5), uv, blur);
}
// The field's rise over `e` canvas heights rightward and downward (one-sided, three
// reads at blur `e`), and the field itself in z.
fn sm_slope(uv: vec2<f32>, e: f32) -> vec3<f32> {
    let f0 = sm_field(uv, e);
    let fx = sm_field(uv + vec2<f32>(e * state.resolution.y / max(state.resolution.x, 1.0), 0.0), e);
    let fy = sm_field(uv + vec2<f32>(0.0, e), e);
    return vec3<f32>(fx - f0, fy - f0, f0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let len = max(f_param(0u), 4.0);
    let wid = max(f_param(1u), 2.0);
    let scale = max(f_param(2u), 1.0);
    let follow = clamp(f_param(3u), 0.0, 1.0);
    let angle = f_param(4u) * TAU;
    let bristles = max(f_param(5u), 1.0);
    let blacks = f_param(6u);
    let saturation = f_param(7u);
    let boil = f_param(8u);
    let under = f_param(9u);
    let gain = f_param(10u);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;

    // orientation: two crosses of the clip's brightness, 8 taps
    let r1 = scale / res;
    let r2 = scale * 2.2 * 0.7071 / res;
    let gx1 = lum(uv + vec2<f32>(r1.x, 0.0)) - lum(uv - vec2<f32>(r1.x, 0.0));
    let gy1 = lum(uv + vec2<f32>(0.0, r1.y)) - lum(uv - vec2<f32>(0.0, r1.y));
    let da = lum(uv + vec2<f32>(r2.x, r2.y)) - lum(uv - vec2<f32>(r2.x, r2.y));
    let db = lum(uv + vec2<f32>(r2.x, -r2.y)) - lum(uv - vec2<f32>(r2.x, -r2.y));
    let g = vec2<f32>(gx1 + 0.5 * (da + db) * 0.7071, gy1 + 0.5 * (da - db) * 0.7071);
    // tangent = gradient turned 90°; where the clip is flat, the default angle
    let fallback = vec2<f32>(cos(angle), sin(angle));
    let strength = smoothstep(0.0, 0.06, length(g)) * follow;
    var tdir = vec2<f32>(-g.y, g.x);
    // a tangent's sign is arbitrary: flip it toward the fallback so blending can't cancel
    tdir = tdir * select(1.0, -1.0, dot(tdir, fallback) < 0.0);
    var u = normalize(mix(fallback, normalize(tdir + vec2<f32>(1e-6, 0.0)), strength) + vec2<f32>(1e-6, 0.0));
    // The map: one read (Mask, Reveal) or three (Follow's slope), none at amount 0.
    let sm_mode = u32(f_param(12u) + 0.5);
    let sm_amt = clamp(f_param(13u), 0.0, 1.0);
    var sm_k = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_FOLLOW) {
            // Along the map's contours (its slope turned 90°), a few strokes wide so the
            // direction is smooth; signed toward the clip's so the blend can't cancel.
            let sl = sm_slope(uv, max(len * 1.5 / res.y, 0.01));
            var mt = vec2<f32>(-sl.y, sl.x);
            mt = mt * select(1.0, -1.0, dot(mt, u) < 0.0);
            let ms = smoothstep(0.0, 0.03, length(sl.xy)) * sm_amt;
            u = normalize(mix(u, normalize(mt + vec2<f32>(1e-6, 0.0)), ms) + vec2<f32>(1e-6, 0.0));
        } else {
            let f = sm_field(uv, 0.003);
            sm_k = select(mix(1.0, f, sm_amt), smoothstep(sm_amt - 0.1, sm_amt, f), sm_mode == M_REVEAL);
        }
    }
    let w = vec2<f32>(-u.y, u.x);

    // hand: stroke layout re-rolls `boil` times a second (0 = fixed canvas)
    // ∫ boil dt (descriptor `integrate`): one re-roll per whole step of the integral.
    let seed = floor(i_param(8u));

    // two anchor grids, half a cell apart: B is laid over A
    let gs = len * 1.6;
    let ia = floor(p / gs);
    let aa = (ia + 0.5) * gs;
    let ib = floor(p / gs + 0.5);
    let ab = ib * gs;
    let sa = stroke_layer(p, aa, u, w, len, wid, ia, seed, bristles, res);
    let sb = stroke_layer(p, ab, u, w, len, wid, ib + vec2<f32>(500.0, 300.0), seed + 1.0, bristles, res);
    // B fades toward its anchor cell's edge, where its strokes would be cut
    let eb = abs(p - ab) / (gs * 0.5);
    let wb = 1.0 - smoothstep(0.55, 0.95, max(eb.x, eb.y));
    let top = sb.cover * wb;
    var col = mix(sa.col * sa.cover, sb.col * sb.cover, step(0.35, top) * smoothstep(0.35, 0.6, top));
    // where neither grid has paint, a thin underpainting of the clip shows (the
    // canvas toned by the same picture), so gaps read as depth, not speckle
    let cover = max(sa.cover, top);
    col = col + tap(uv).rgb * under * (1.0 - smoothstep(0.0, 0.5, cover));

    // paint: lift the darks off black, a touch of extra saturation
    let l = sqrt(max(dot(col, LUMA), 0.0));
    let keep = smoothstep(blacks, blacks + 0.08, l);
    let grey = vec3<f32>(dot(col, LUMA));
    col = max(mix(grey, col, saturation), vec3<f32>(0.0)) * keep;
    let a = clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0);
    var out = vec4<f32>(col, a) * (mask * gain);
    if (sm_amt > 0.0) {
        out *= sm_k;
    }
    return out;
}
