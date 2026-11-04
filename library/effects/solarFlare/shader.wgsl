// solarFlare — a generator: a blazing sun on black, a white-hot core, a gold corona and
// slow filamentary rays that drift outward and fall to exactly black at `reach`.
// Adapted from "CosmicFlare" by mojovideotech, based on "Flaring" by nimitz
// (shadertoy lsSGzy). Ported and reworked for WZRD.
//
// Polar-domain fbm as in the original (the angle as a point on a circle, so there is no
// seam; the radius in both noise axes, so filaments curve), each octave read as
// sin(noise · sharpness) for thin filaments. Instead of the original's unclamped
// "mix toward white" (which went negative), the fbm sets how far each ray reaches; the
// corona and core sit on top, and everything is windowed to 0 at `reach`.
// Styles: Sun / Eclipse (black disc, a thin limb ring, streamers) / Starburst (small
// core, sharp thin rays, faint diffraction spikes).
// Wall hooks: `rake` (relief facing the sun brightens, facing away dims; surface_normal,
// no change without depth) and `catch` (rays glint on the wall's edges; edges_canny,
// no change without the map). Audio (scaled by `react`): a low kick swells the core and
// runs a flare ring out along the rays, the high band shimmers the filaments, the low
// band breathes the corona.
// Surface (f_param 18–20, the map trio): Mask / Reveal / Warp (the rays bend along the
// map's slope) / Drive (the map sets the ray length locally).

const TAU: f32 = 6.2831853;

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
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i).x, hash22(i + vec2<f32>(1.0, 0.0)).x, u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)).x, hash22(i + vec2<f32>(1.0, 1.0)).x, u.x), u.y);
}
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}

// The original's octave rotation (×2, detuned to 2.02 so peaks never line up).
const M2 = mat2x2<f32>(1.616, 1.212, -1.212, 1.616);

// Warp fbm: two plain octaves, 0..1.
fn fbm2(p0: vec2<f32>) -> f32 {
    let p = p0 * 0.44;
    return (vnoise(p) * 2.0 + vnoise(M2 * p + vec2<f32>(3.1, 1.7))) / 3.0;
}

// Filament fbm: each octave read as sin(noise · freq), so the field folds into thin
// ridges. `oct` 3–5, the last octave fades in fractionally (the dial never pops).
// Normalised to 0..1.
fn fbm_fil(p0: vec2<f32>, oct: f32, freq: f32, ph: f32) -> f32 {
    var p = p0 * 0.44;
    var amp = 0.5; var s = 0.0; var norm = 0.0;
    for (var i = 0; i < 5; i = i + 1) {
        let w = clamp(oct - f32(i), 0.0, 1.0);
        if (w <= 0.0) { break; }
        s += amp * w * (sin(vnoise(p) * freq + ph) * 0.5 + 0.5);
        norm += amp * w;
        p = M2 * p + vec2<f32>(5.3, 2.9);
        amp *= 0.5;
    }
    return s / max(norm, 1e-4);
}

// A palette: the core colour, plus a heat ramp from the inner corona (h = 1) to the ray
// tips at reach (h = 0), walked in Oklch so the hue turns (gold → orange → red) without
// passing through grey. Custom mixes the two picked colours.
struct Pal { core: vec3<f32>, inner: vec3<f32>, outer: vec3<f32>, lch: vec4<f32> };
fn palette(mode: u32, temp: f32) -> Pal {
    var p: Pal;
    if (mode == 3u) {
        let a = c_param(0u).rgb; let b = c_param(1u).rgb;
        p.inner = a * a;
        p.outer = b * b;
        p.core = mix(vec3<f32>(1.0), p.inner, 0.25);
        p.lch = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return p;
    }
    var hue = 1.4; var chroma = 0.16; var shift = -0.9;
    if (mode == 0u) {
        // red dwarf → gold sun → white → blue giant; chroma passes 0 where the hue
        // flips from warm to cold, so the sweep is continuous.
        if (temp < 0.33) {
            let k = temp / 0.33;
            hue = mix(0.8, 1.4, k); chroma = mix(0.19, 0.16, k); shift = mix(-0.4, -0.9, k);
        } else if (temp < 0.66) {
            let k = (temp - 0.33) / 0.33;
            hue = mix(1.4, 1.6, k); chroma = mix(0.16, 0.0, k); shift = mix(-0.9, -0.3, k);
        } else {
            let k = (temp - 0.66) / 0.34;
            hue = 4.4; chroma = mix(0.0, 0.14, k); shift = 0.5;
        }
    } else if (mode == 1u) {
        hue = 3.6 + (temp - 0.33) * 1.2; chroma = 0.13; shift = 0.75;
    } else {
        hue = 6.35 + (temp - 0.33) * 1.2; chroma = 0.18; shift = -0.8;
    }
    p.core = oklch(0.98, chroma * 0.15, hue);
    p.lch = vec4<f32>(hue, chroma, shift, 0.0);
    return p;
}
fn ramp_col(p: Pal, h: f32) -> vec3<f32> {
    if (p.lch.w > 0.5) { return mix(p.outer, p.inner, h); }
    return oklch(mix(0.6, 0.9, h), p.lch.y * mix(1.35, 0.75, h), p.lch.x + p.lch.z * (1.0 - h));
}

// ── The surface-map trio: f_param 18 map (catalog index), 19 mode, 20 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DRIVE: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(18u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let style = u32(f_param(0u) + 0.5);
    let core_size = f_param(1u);
    let reach0 = f_param(2u);
    let density = f_param(3u);
    var ray_len = clamp(f_param(4u), 0.0, 1.0);
    let sharp = f_param(5u);
    let warp = clamp(f_param(6u), 0.0, 1.0);
    let octaves = clamp(f_param(7u), 1.0, 5.0);
    let pal_mode = u32(f_param(9u) + 0.5);
    let temp = clamp(f_param(10u), 0.0, 1.0);
    let gain = f_param(11u);
    let canvas = f_param(12u) >= 0.5;
    let rake = clamp(f_param(15u), 0.0, 1.0);
    let catch_k = clamp(f_param(16u), 0.0, 1.0);
    let react = clamp(f_param(17u), 0.0, 1.0);
    let sm_mode = u32(f_param(19u) + 0.5);
    let sm_amt = clamp(f_param(20u), 0.0, 1.0);

    // ── Frame: region-local (centroid, bbox height, per-region seed) or one canvas sun.
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let b = region_bbox();
    var centre = region_centroid() + vec2<f32>(f_param(13u) * (b.z - b.x), f_param(14u) * (b.w - b.y));
    var fh = max(b.w - b.y, 0.05);
    var seed = region_seed();
    if (canvas) {
        centre = vec2<f32>(0.5 + f_param(13u), 0.5 + f_param(14u));
        fh = 1.0;
        seed = 0.0;
    }
    var d = (uv - centre) * vec2<f32>(aspect, 1.0) / fh;   // frame units, y down

    // ── Audio (all scaled by react).
    let kick = clamp(state.onset_low, 0.0, 1.0) * react;
    let low = clamp(state.audio_low, 0.0, 1.0) * react;
    let high = clamp(state.audio_high, 0.0, 1.0) * react;
    let reach = max(reach0 * (1.0 + 0.1 * low), core_size * 1.6 + 0.02);
    if (length(d) > reach * 1.1) { return vec4<f32>(0.0); }

    // ── The map trio: one read (Mask, Reveal, Drive) or three (Warp's slope); none at 0.
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let e = 0.02;
            let f0 = sm_field(uv, e);
            let fx = sm_field(uv + vec2<f32>(e / aspect, 0.0), e);
            let fy = sm_field(uv + vec2<f32>(0.0, e), e);
            d -= vec2<f32>(fx - f0, fy - f0) * (0.4 * sm_amt / fh);
        } else {
            sm_f = sm_field(uv, 0.004);
            if (sm_mode == M_DRIVE) { ray_len = mix(ray_len, sm_f, sm_amt); }
        }
    }
    let rn = length(d);

    // ── Style.
    var rc = core_size;
    var c0 = 0.26;          // corona: the share of `reach` every angle gets
    var p_ray = 1.6;        // ray contrast
    var dens = density;
    var sharp_k = sharp;
    if (style == 1u) {
        rc = core_size * 1.6; c0 = 0.16; p_ray = 1.6; dens = density * 0.85;
    } else if (style == 2u) {
        rc = core_size * 0.45; c0 = 0.05; p_ray = 4.0; dens = density * 1.4; sharp_k = sharp * 1.7;
    }
    rc *= 1.0 + 0.3 * kick;  // the kick swells the core

    // ── Polar domain. The phase is ∫ speed dt; rotation wraps at 2π (seamless), the
    // outward drift every 2048 units (about 3 h at speed 1).
    let phase = i_param(8u);
    let rot = (phase * 0.02 + seed * TAU) % TAU;
    let t_out = (phase * 0.18) % 2048.0;
    let t_w = (phase * 0.06) % 2048.0;
    let dir0 = d / max(rn, 1e-5);
    let cr = cos(rot); let sr = sin(rot);
    let dir = vec2<f32>(dir0.x * cr - dir0.y * sr, dir0.x * sr + dir0.y * cr);
    var a = dir * (dens * 0.5);
    let kr = mix(7.0, 1.5, ray_len);                  // radial frequency: long rays vary slowly
    let rho = rn * kr - t_out + seed * 13.0;
    if (warp > 0.0) {
        let w1 = fbm2(vec2<f32>(a.y * 0.5 + t_w, rho * 0.5 + a.x * 0.2) + vec2<f32>(7.1, 3.3));
        let w2 = fbm2(vec2<f32>(rho * 0.5 + a.y * 0.1, a.x * 0.5 - t_w) + vec2<f32>(1.9, 8.4));
        a += (vec2<f32>(w1, w2) - 0.5) * (dens * 0.35 * warp);
    }
    let ph = high * 1.6;                                  // the high band slides the filaments
    let val = fbm_fil(vec2<f32>(rho + a.y, rho + a.x - 0.1 * a.y), octaves, sharp_k, ph);

    // ── Rays: the fbm decides how far this angle reaches.
    let s = smoothstep(0.3, 0.82, 1.0 - val);
    let ray = s * s * select(1.0, s, p_ray > 1.5) * select(1.0, s * s, p_ray > 3.0);
    let ext = rc + (reach - rc) * (c0 + (1.0 - c0) * ray);
    let x = clamp((rn - rc) / max(ext - rc, 1e-4), 0.0, 1.0);
    let fall = 1.0 - x;
    let q = mix(3.2, 1.0, ray_len);
    var e_ray = pow(max(fall, 0.0), q) * (0.4 + 1.4 * ray);
    // Fine filaments inside each ray: a noise in the angle, stretched along the radius
    // (one call). The high band slides them sideways: shimmer.
    let fil = vnoise(dir * (dens * 2.6) + vec2<f32>(rho * 0.12 + high * 0.8, seed * 29.0 - rho * 0.07));
    e_ray *= 0.35 + 1.1 * fil * fil * (3.0 - 2.0 * fil);
    e_ray *= 1.0 + 0.35 * high * sin(val * 41.0 + (state.time * 7.0) % (TAU * 100.0));

    // A kick: a flare ring runs out to reach, lighting the rays as it passes.
    let ring_r = rc + state.beat_phase * (reach - rc);
    let rd = (rn - ring_r) / (0.025 + 0.02 * reach);
    let ring = exp(-rd * rd) * kick;
    e_ray *= 1.0 + 2.2 * ring;
    let e_ring = ring * (0.2 + 0.8 * ray) * 0.9;

    // Corona round the core (every angle), floored so it never washes the circle.
    let dr = max(rn - rc, 0.0);
    var e_cor = max(exp(-dr / (0.07 * reach)) - 0.03, 0.0) * (0.75 + 0.35 * low);

    // Core.
    var e_core = 0.0;
    var e_limb = 0.0;
    var outside = 1.0;
    if (style == 0u) {
        e_core = (1.0 - smoothstep(rc * 0.7, rc, rn)) * 3.5 + max(exp(-rn / (rc * 0.9)) - 0.05, 0.0) * 1.5;
    } else if (style == 1u) {
        // The moon's disc is black: corona and rays start at its limb.
        outside = smoothstep(rc, rc * 1.015 + 0.002, rn);
        let lw = 0.004 + 0.03 * rc;
        let ld = (rn - rc * 1.01) / lw;
        e_limb = exp(-ld * ld) * 2.2 * (1.0 + 0.6 * kick);
        e_cor *= 1.2;
    } else {
        e_core = (1.0 - smoothstep(rc * 0.5, rc, rn)) * 4.0 + max(exp(-rn / (rc * 0.6)) - 0.05, 0.0) * 2.0;
        // Faint diffraction spikes, fading out along their length.
        let sp_fade = max(1.0 - rn / reach, 0.0);
        let sp = (exp(-abs(d.x) * 260.0) + exp(-abs(d.y) * 260.0)) * sp_fade * sp_fade * sp_fade;
        e_core += sp * 0.9;
    }

    // ── Wall hooks.
    var e_glint = 0.0;
    if (catch_k > 0.0) {
        // Rays glint where they cross the wall's edges (0 without the map: no change).
        let edge = conditioning(MAP_EDGES_CANNY, uv, 0.0015).r;
        e_glint = catch_k * edge * min(e_ray + e_cor, 1.5) * 2.0;
    }

    // ── Colour: core white, a heat ramp from inner to outer across the reach.
    let pal = palette(pal_mode, temp);
    let h = clamp(1.0 - (rn - rc) / max(reach - rc, 1e-4), 0.0, 1.0);
    let hot = min(e_ray * 0.5, 1.0);
    let ray_col = ramp_col(pal, h * (1.0 - 0.3 * hot) + 0.3 * hot);
    let inner = ramp_col(pal, 1.0);
    var col = pal.core * (e_core + e_glint)
            + mix(inner, pal.core, 0.5) * e_cor
            + ray_col * e_ray * 0.9
            + inner * e_ring
            + mix(pal.core, ramp_col(pal, 0.3), 0.5) * e_limb;
    col *= outside;
    let window = 1.0 - smoothstep(0.8 * reach, reach, rn);
    col *= window;

    if (rake > 0.0) {
        // The relief lit by the sun: facets turned toward its centre (z toward the
        // viewer, the sun a little in front of the wall) brighten, the far sides dim.
        // A flat wall or no depth map: n = (0,0,1), dot = l.z, factor 1.
        let n = surface_normal(uv, 0.004);
        let v = centre - uv;
        let l = normalize(vec3<f32>(v.x * aspect, -v.y, 0.18));
        col *= clamp(1.0 + rake * 10.0 * (dot(n, l) - l.z), 0.1, 3.0);
    }

    col = vec3<f32>(1.0) - exp(-col);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
