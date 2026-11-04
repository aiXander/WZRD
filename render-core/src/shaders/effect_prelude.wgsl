// Shared shader prelude — every effect (built-in or user-authored) is
// compiled as `prelude + effect_body + main`. The structs and bind groups
// here are the contract user WGSL writes against (§3.6, D15).
//
// Output contract: `effect(uv, mask) -> vec4<f32>` returns **premultiplied
// RGBA** (`rgb * intensity`, `intensity`). The compositor blends additively
// (One + One), so naked RGB would dump full-brightness light everywhere the
// shader runs and a dark layer would still contribute. Bake the mask and
// any intensity scalar into the alpha, then multiply rgb by that alpha.

// Audio fields (`audio_low/mid/high`, `onset_low/mid/high`) arrive over
// OSC from the Realtime Audio Feature Server (see audio_refactor_plan.md
// §3.1). `audio_*` floats are already auto-scaled into ~[0, 1]; onset_*
// are decaying envelopes stamped by `/audio/onset/<band>` triggers and
// read with `exp(-dt/τ)` on the engine side. No `audio_rms` in v1 — pick
// a band explicitly if you want "loudness."
struct FrameState {
    time: f32,
    bar_phase: f32,
    beat_phase: f32,
    bpm: f32,
    audio_low: f32,
    audio_mid: f32,
    audio_high: f32,
    onset_low: f32,
    onset_mid: f32,
    onset_high: f32,
    // 1 when the pack has a depth map (`depth_bound()`), else 0.
    depth_bound: f32,
    _pad1: f32,
    resolution: vec4<f32>,   // (width, height, _, _)
};

struct LayerParams {
    slice: u32,
    effect_id: u32,
    // §5.2 per-region identity — position of this pass within its layer's
    // resolved selection, plus a stable per-region random and uv geometry.
    region_index: u32,
    region_count: u32,
    region_seed: f32,
    // Operator layer fader (0..1) — the `@opacity`/`@mute`/`@solo` override
    // trio folded into one scalar by the compositor. Applied by `fs_main`
    // after `effect()` returns, so user WGSL never has to honour it.
    opacity: f32,
    centroid_uv: vec2<f32>,
    bbox_uv: vec4<f32>,      // (min_x, min_y, max_x, max_y), uv space
    // 32 scalar slots packed into eight vec4s (std140 16-byte alignment).
    params_f: array<vec4<f32>, 8>,
    // 4 colour slots.
    params_c: array<vec4<f32>, 4>,
    // Gig plan C5 image placement: the uv rect the image is stretched into
    // (min_x, min_y, max_x, max_y) — the region's source box under
    // "region", the whole canvas under "canvas".
    image_box: vec4<f32>,
    // (bound 0|1, encoding 0 = sRGB-decoded RGBA (straight alpha) | 1 =
    // scaled YCoCg (HAP Q), 1 / image_box width, 1 / image_box height).
    image_meta: vec4<f32>,
    // A clip fade's outgoing image: rect and meta as above.
    image_from_box: vec4<f32>,
    image_from_meta: vec4<f32>,
    // (mix 0..1, mode, image fading 0|1, layer 0 | 1 entering | 2 leaving) —
    // see `_clip_fade` and `_layer_fade`.
    fade: vec4<f32>,
};

@group(0) @binding(0) var mask_atlas: texture_2d_array<f32>;
@group(0) @binding(1) var mask_sampler: sampler;
@group(0) @binding(2) var<uniform> state: FrameState;
@group(0) @binding(3) var<uniform> layer: LayerParams;
// The layer's `image` input (a HAP clip frame or a still). Passes without
// one bind a 1×1 transparent texture, so `sample_image` is always legal.
@group(0) @binding(4) var image_tex: texture_2d<f32>;
@group(0) @binding(5) var image_sampler: sampler;
// The clip a clip fade is leaving (a 1×1 transparent texture otherwise).
@group(0) @binding(6) var image_from_tex: texture_2d<f32>;
// The pack's depth map (`sample_depth`; a 1×1 transparent texture without one).
@group(0) @binding(7) var depth_tex: texture_2d<f32>;

// Helper accessors so effect code reads `f_param(0u)` instead of unpacking
// vec4 lanes by hand.
fn f_param(i: u32) -> f32 {
    let v = layer.params_f[i >> 2u];
    let lane = i & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn c_param(i: u32) -> vec4<f32> {
    return layer.params_c[i];
}

// §5.2 per-region identity accessors. One layer over N regions gets a
// distinct value per pass, so a single effect can vary organically across
// its selection instead of animating in lockstep:
//   - `phase += region_seed()` desynchronizes N copies of a cycle for free
//     (seed is a stable hash of the region *id* — survives re-segmentation);
//   - `region_index()` / `region_count()` support ordered ramps/cascades;
//   - `region_centroid()` / `region_bbox()` locate the region for radial
//     blooms, distance falloffs, per-region uv normalization.
fn region_seed() -> f32 { return layer.region_seed; }
fn region_index() -> u32 { return layer.region_index; }
fn region_count() -> u32 { return layer.region_count; }
fn region_centroid() -> vec2<f32> { return layer.centroid_uv; }
fn region_bbox() -> vec4<f32> { return layer.bbox_uv; }

// The old names of the accessors above. They stay forever: every existing
// show's shaders call them.
fn layer_seed() -> f32 { return region_seed(); }
fn layer_index() -> u32 { return region_index(); }
fn layer_count() -> u32 { return region_count(); }
fn layer_centroid() -> vec2<f32> { return region_centroid(); }
fn layer_bbox() -> vec4<f32> { return region_bbox(); }

// Re-sample this region's mask at an arbitrary UV. Useful for spatial
// effects (wobble, displacement) that need to test whether a *displaced*
// pixel falls inside the semantic region. Calling it makes the effect
// full-canvas (§2.4 output bounds) unless its descriptor declares
// `"bounds": "region"`. Explicit LOD (the atlas has one mip — identical
// result), so it is legal in non-uniform control flow and an effect may
// early-out on `mask == 0`.
fn sample_mask(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(mask_atlas, mask_sampler, uv, i32(layer.slice), 0.0).r;
}

// One image, at canvas uv: premultiplied RGBA, transparent outside its box or
// when unbound. Explicit LOD, so it is legal in non-uniform control flow.
fn _clip_tap(tex: texture_2d<f32>, uv: vec2<f32>, b: vec4<f32>, info: vec4<f32>) -> vec4<f32> {
    let local = (uv - b.xy) * info.zw;
    let inside = all(local >= vec2<f32>(0.0)) && all(local <= vec2<f32>(1.0));
    if (info.x < 0.5 || !inside) {
        return vec4<f32>(0.0);
    }
    let t = textureSampleLevel(tex, image_sampler, local, 0.0);
    if (info.y > 0.5) {
        if (info.y > 1.5) {
            // A chain stage's output: already linear + premultiplied. A generator
            // may return light with alpha 0 (it only adds), which a clip effect
            // that reads alpha would take for nothing.
            return vec4<f32>(t.rgb, clamp(max(t.a, max(t.r, max(t.g, t.b))), 0.0, 1.0));
        }
        // Scaled YCoCg in DXT5 (HAP Q): rgba = (Co, Cg, scale, Y), values
        // sRGB-encoded — convert, then decode to linear light.
        let scale = t.z * (255.0 / 8.0) + 1.0;
        let co = (t.x - 0.5 * 256.0 / 255.0) / scale;
        let cg = (t.y - 0.5 * 256.0 / 255.0) / scale;
        let enc = clamp(vec3<f32>(t.w + co - cg, t.w + cg, t.w - co - cg), vec3<f32>(0.0), vec3<f32>(1.0));
        let lo = enc / 12.92;
        let hi = pow((enc + 0.055) / 1.055, vec3<f32>(2.4));
        return vec4<f32>(select(hi, lo, enc <= vec3<f32>(0.04045)), 1.0);
    }
    return vec4<f32>(t.rgb * t.a, t.a);
}

fn _clip_to(uv: vec2<f32>) -> vec4<f32> {
    return _clip_tap(image_tex, uv, layer.image_box, layer.image_meta);
}

fn _clip_from(uv: vec2<f32>) -> vec4<f32> {
    return _clip_tap(image_from_tex, uv, layer.image_from_box, layer.image_from_meta);
}

// Perceptual brightness of a premultiplied colour (the sqrt undoes linear light
// well enough for a threshold).
fn _clip_luma(c: vec4<f32>) -> f32 {
    return sqrt(max(dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
}

// The clip-fade modes, as the weight on the picture coming in and on the one
// going out (the order is `drivers::ClipFade`'s, persisted). Every mode is 0 at
// its start and 1 at its end, and a change of clip and a layer entering or
// leaving share them, so a clip and a shader clip fade alike.
//   0 alpha: a plain dissolve.
//   1 add: both at full light through the middle, a bloom instead of a dip.
//   2 luma: the new picture's highlights burn in first, the old one's shadows
//     go first.
const _LUMA_SOFT = 0.25;

fn _fade_in_weight(c: vec4<f32>) -> f32 {
    let m = layer.fade.x;
    let mode = u32(layer.fade.y);
    if (mode == 1u) { return min(m * 2.0, 1.0); }
    if (mode == 2u) { return clamp((m * (1.0 + _LUMA_SOFT) - (1.0 - _clip_luma(c))) / _LUMA_SOFT, 0.0, 1.0); }
    return m;
}

fn _fade_out_weight(c: vec4<f32>) -> f32 {
    let m = layer.fade.x;
    let mode = u32(layer.fade.y);
    if (mode == 1u) { return min((1.0 - m) * 2.0, 1.0); }
    if (mode == 2u) { return 1.0 - clamp((m * (1.0 + _LUMA_SOFT) - _clip_luma(c)) / _LUMA_SOFT, 0.0, 1.0); }
    return 1.0 - m;
}

// A layer's clip changing: both pictures under the effect.
fn _clip_fade(uv: vec2<f32>) -> vec4<f32> {
    let a = _clip_from(uv);
    let b = _clip_to(uv);
    let c = a * _fade_out_weight(a) + b * _fade_in_weight(b);
    return vec4<f32>(c.rgb, min(c.a, 1.0));
}

// A layer entering or leaving the scene: there is only its own output to fade
// (`fs_main` calls this after `effect()`, so a shader clip fades untouched).
fn _layer_fade(c: vec4<f32>) -> vec4<f32> {
    if (layer.fade.w < 0.5) {
        return c;
    }
    if (layer.fade.w < 1.5) {
        return c * _fade_in_weight(c);
    }
    return c * _fade_out_weight(c);
}

// Sample the layer's `image` input at canvas uv. Returns premultiplied
// RGBA, transparent outside the image's placement box (and everywhere when
// no image is bound). Uses an explicit LOD so it is legal in non-uniform
// control flow — call it from any branch, at any displaced uv. While the
// layer's clip changes it reads the fade between the two (every effect gets
// clip fades without knowing about them).
fn sample_image(uv: vec2<f32>) -> vec4<f32> {
    if (layer.fade.z < 0.5) {
        return _clip_to(uv);
    }
    return _clip_fade(uv);
}

// An effect whose image defaults to the surface also gets the pack's other photo:
// `sample_image` reads the lit crop, this the darkened surface, whole canvas, raised
// to the lit crop's average brightness (`image_from_meta.y`; the raw file is ~20×
// dimmer, so a blend would only ever fade to black). It shares the slot of a clip
// fade's outgoing picture, so while the layer's image fades it reads as unbound.
// Unbound too when the pack has one photo, or the scene sets `image`: check
// `image_alt_bound()` and use `sample_image` alone then.
fn image_alt_bound() -> bool {
    return layer.fade.z < 0.5 && layer.image_from_meta.x > 0.5;
}

fn sample_image_alt(uv: vec2<f32>) -> vec4<f32> {
    let t = textureSampleLevel(image_from_tex, image_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
    return vec4<f32>(t.rgb * t.a * layer.image_from_meta.y, t.a);
}

// The surface's depth map (the pack's `depth.png`, made by show setup from the
// locked crop), at canvas uv, bilinear: 1 = the nearest surface, about 0.04 = the
// farthest, 0 = no surface (sky, voids). Relative, normalised per show. Every layer
// can read it; a pack without one reads 0 everywhere, so check `depth_bound()`.
fn depth_bound() -> bool {
    return state.depth_bound > 0.5;
}

fn sample_depth(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(depth_tex, image_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
}
