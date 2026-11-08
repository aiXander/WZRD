// inkBleed — light spreads like ink in wet paper (a memory effect: shader-memory K1,
// and the proof that memory and the surface reads compose).
//
// `update`: a 3×3 diffusion of last frame's ink (`flow` = its step, 1–4 px), its
// weights steered along the
// wall's grain (`surface_flow`: mortar lines, planks, carvings; `grain` = how much),
// its speed scaled by how much light the wall returns here (`surface_albedo`), so
// the ink runs along mortar, pools on pale stone and stops where the wall turns dark
// (`stone` = where that cut sits), and unevenly through a fixed paper-fibre noise,
// so the front creeps instead of blurring. The clip's bright parts (over `threshold`) drop
// fresh ink, coloured by the clip × `ink`. Taking the max with the drop keeps the ink
// bounded at any `decay`: diffusion only averages. `effect`: clip × `base` with the
// ink over it.
//
// `decay` (K15): 0 = ink gone next frame, 1 = it never dries; retention per second =
// decay⁴. Memory is canvas-texel aligned: a neighbour is one canvas pixel.
// Surface (f_param 7–9, the map trio): Mask the picture by the picked map; Wet lets the
// map decide where ink runs (on lineart it wicks along the wall's drawing and stops
// between its lines); Drop lets the map decide where the clip drops ink (fresh ink only
// on its white, which then bleeds outward). `update_mapped` carries both; `update` stays
// the original line for line, so amount 0 is the same arithmetic. The wall's static
// terms (grain, albedo, fibre) are baked once by `prepare`.

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

fn decay_factor(decay: f32) -> f32 {
    let d = clamp(decay, 0.0, 1.0);
    return select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0);
}

// How freely ink moves here: 0 on dark slate, glass, sky; 1 on pale stone. `a` = the
// albedo's luma (the bake's z).
fn wet_at(a: f32) -> f32 {
    let stone = clamp(f_param(4u), 0.0, 1.0);
    let lo = mix(0.05, 0.6, stone);
    return smoothstep(lo, lo + 0.35, a);
}

// Paper fibre: a fixed two-octave value noise in canvas pixels, so the ink's front
// creeps unevenly instead of growing as a smooth blur.
fn hash2(p: vec2<f32>) -> f32 {
    var v = vec2<u32>(vec2<i32>(p) + vec2<i32>(65536)) * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u;
    return f32(v.x) * 2.3283064e-10;
}
fn vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(hash2(i + vec2<f32>(0.0, 1.0)), hash2(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}
fn fibre(p: vec2<f32>) -> f32 {
    return 0.65 * vnoise2(p / 7.0) + 0.35 * vnoise2(p / 2.5 + vec2<f32>(19.3, 7.1));
}

// The wall's part of the update, baked once (shader-memory P1, `fn prepare`): every term
// that depends only on the texel, read as one tap instead of 9 surface taps and 8
// hashes. xy = the grain's direction × √coherence (so |xy|² is the coherence), z = the
// albedo's luma (`stone` cuts it per frame), w = coverage × the paper fibre's spread
// (0.15 … 1).
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let g = surface_flow(uv, 0.006);
    let dir = normalize(vec2<f32>(g.x * res.x, g.y * res.y) + vec2<f32>(1e-6, 0.0));
    let wick = smoothstep(0.25, 0.75, fibre(uv * res));
    return vec4<f32>(dir * sqrt(max(g.z, 0.0)), dot(surface_albedo(uv, 0.004), LUMA),
                     surface_coverage(uv, 0.0) * mix(0.15, 1.0, wick));
}

// The 3×3 diffusion of last frame's ink, its weights steered along the grain (`wall` =
// the bake here, `grain` the dial): along the grain weighs up to 4×, across it fades out.
fn diffuse(uv: vec2<f32>, step: vec2<f32>, wall: vec4<f32>, grain: f32) -> vec3<f32> {
    // steer = grain · coherence; along = dot(o, dir), so along² · coherence = dot(o, xy)².
    let coh = dot(wall.xy, wall.xy);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            if (i == 0 && j == 0) { continue; }
            let o = vec2<f32>(f32(i), f32(j));
            let along = dot(normalize(o), wall.xy);
            let w = max(1.0 + grain * (4.0 * along * along - coh), 0.02) / length(o);
            sum += sample_feedback(uv + o * step).rgb * w;
            weight += w;
        }
    }
    return sum / max(weight, 1e-4);
}

// ── The surface-map trio: f_param 7 map (catalog index), 8 mode, 9 amount ──
const M_MASK: u32 = 0u;
const M_WET: u32 = 1u;
const M_DROP: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(7u) + 0.5), uv, blur);
}

// The update with the map acting (amount > 0, Wet or Drop).
fn update_mapped(uv: vec2<f32>) -> vec4<f32> {
    let thr = f_param(0u);
    let flow = clamp(f_param(2u), 0.0, 1.0);
    let grain = clamp(f_param(3u), 0.0, 1.0);
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    // The diffusion step, in canvas pixels: a wider step spreads faster (∝ step²).
    let step = (1.0 + 3.0 * flow) / res;

    // The grain (direction and how sure the wall is of it), the albedo and the fibre: baked.
    let wall = sample_prepared(uv, 0.0);
    let here = sample_feedback(uv).rgb;
    let avg = diffuse(uv, step, wall, grain);
    // The map: one read, at the pixel.
    let sm_mode = u32(f_param(8u) + 0.5);
    let sm_amt = clamp(f_param(9u), 0.0, 1.0);
    let fm = sm_field(uv, 0.002);
    // Wet: the map's white is wet paper, its black dry (a little creep stays, so the
    // front can cross a gap of a pixel or two in the drawing).
    let wet_k = select(1.0, mix(1.0, 0.04 + 0.96 * fm, sm_amt), sm_mode == M_WET);
    // Spreads where the wall is wet (pale) and the paper's fibre lets it.
    let spread = clamp(wet_at(wall.z) * wet_k * wall.w * state.dt * 40.0, 0.0, 0.9);
    let ink = mix(here, avg, spread) * decay_factor(f_param(1u));

    let tint = c_param(0u).rgb * c_param(0u).rgb;
    let c = fx_in(uv);
    let b = sqrt(max(dot(c.rgb, LUMA), 0.0));
    // Drop: the clip drops ink on the map's white only (and a little more readily there).
    let drop_k = select(1.0, mix(1.0, smoothstep(0.2, 0.6, fm), sm_amt), sm_mode == M_DROP);
    let drop = c.rgb * tint * smoothstep(thr, thr + 0.15, b) * drop_k;
    return vec4<f32>(max(ink, drop), 0.0);
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    if (f_param(9u) > 0.0 && u32(f_param(8u) + 0.5) != M_MASK) { return update_mapped(uv); }
    let thr = f_param(0u);
    let flow = clamp(f_param(2u), 0.0, 1.0);
    let grain = clamp(f_param(3u), 0.0, 1.0);
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    // The diffusion step, in canvas pixels: a wider step spreads faster (∝ step²).
    let step = (1.0 + 3.0 * flow) / res;

    // The grain (direction and how sure the wall is of it), the albedo and the fibre: baked.
    let wall = sample_prepared(uv, 0.0);
    let here = sample_feedback(uv).rgb;
    let avg = diffuse(uv, step, wall, grain);
    // Spreads where the wall is wet (pale) and the paper's fibre lets it.
    let spread = clamp(wet_at(wall.z) * wall.w * state.dt * 40.0, 0.0, 0.9);
    let ink = mix(here, avg, spread) * decay_factor(f_param(1u));

    let tint = c_param(0u).rgb * c_param(0u).rgb;
    let c = fx_in(uv);
    let b = sqrt(max(dot(c.rgb, LUMA), 0.0));
    let drop = c.rgb * tint * smoothstep(thr, thr + 0.15, b);
    return vec4<f32>(max(ink, drop), 0.0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let base = f_param(5u);
    let gain = f_param(6u);
    var shown = max(fx_in(uv).rgb * base, sample_feedback(uv).rgb);
    if (f_param(9u) > 0.0 && u32(f_param(8u) + 0.5) == M_MASK) {
        shown *= mix(1.0, sm_field(uv, 0.002), clamp(f_param(9u), 0.0, 1.0));
    }
    return vec4<f32>(shown, clamp(max(shown.r, max(shown.g, shown.b)), 0.0, 1.0)) * (mask * gain);
}
