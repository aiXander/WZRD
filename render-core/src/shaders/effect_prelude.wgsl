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
// OSC from the Realtime Audio Feature Server (its wire contract: that repo's
// README; the engine side: `osc.rs`). `audio_*` floats are already auto-scaled into ~[0, 1]; onset_*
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
    // Transport seconds this frame advanced (speed master applied), clamped to
    // ≤ 1/15 s; 0 when paused, and then no `update` runs (shader-memory K8). Scale
    // per-frame rates by it so a memory means the same at any frame rate.
    dt: f32,
    resolution: vec4<f32>,   // (width, height, _, _)
    // Surface reads (shader-memory S1/S2): (conditioning maps present, one bit per
    // catalog index; dark photo bound 0|1; wall bundle loaded 0|1; relief map bound 0|1).
    surface_flags: vec4<u32>,
    // (wall_luma, albedo_max, reflectance_contrast, spare): `surface_albedo`'s inputs,
    // the wall model's own numbers (`wall_model.json`), so an edit reaches shaders live.
    wall: vec4<f32>,
    // Beats played (4 per bar), on the operator's tapped grid. Never `time * bpm / 60`:
    // `bpm` moves while a tap eases in, and hours of `time` make that race.
    beats: f32,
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
    // (0 = unbound, else 1 + read mode bits: 2 / 4 = mirror-tiled along x / y,
    // 8 = axes swapped, 16 / 32 = read backwards along a mirrored x / y, + a mirror's blend as the fraction; encoding 0 = sRGB-decoded RGBA (straight alpha) | 1 =
    // scaled YCoCg (HAP Q), 1 / image_box width, 1 / image_box height).
    image_meta: vec4<f32>,
    // A clip fade's outgoing image: rect and meta as above.
    image_from_box: vec4<f32>,
    image_from_meta: vec4<f32>,
    // (mix 0..1, mode, image fading 0|1, layer 0 | 1 entering | 2 leaving) —
    // see `_clip_fade` and `_layer_fade`.
    fade: vec4<f32>,
    // The pass's shape in `sdf_atlas` (S4): (slice, 1 / its deepest inside distance,
    // landed 0|1, spare). Until it lands `region_sdf` reads deep inside.
    sdf: vec4<f32>,
    // The `@bypass` override (0..1 dry): at 1 `fs_main` hands the pass's `image` on
    // instead of calling `effect()`; between, it mixes it back in. Read only there.
    bypass: f32,
    // The layer's blend's alpha (`scene.rs::BlendMode::alpha_code`), read only by
    // `fs_main`: 0 as returned, 1 clamped to 0..1, 2 the picture's luma.
    blend_alpha: f32,
    // Seamless loops: how far the image's end has cross-faded into its start
    // (binding 7), and the same for a clip fade's outgoing image (binding 16).
    // 0 = one read. See `_clip_to` / `_clip_from`.
    seam: vec2<f32>,
    // Integrated dials (D1), parallel to `params_f`: ∫ value · d(clock) for a dial
    // whose descriptor declares `integrate`, 0 for any other. Read with `i_param`.
    params_i: array<vec4<f32>, 8>,
    // The uv rect the layer's memory covers (shader-memory K4): the union of its
    // regions' boxes + a texel, the whole canvas for a canvas layer.
    layer_box: vec4<f32>,
    // (the age this frame's last update sees, the age this frame's tick sees (K12,
    // `slots_age`), flags: 1 memory bound | 2 diagnosing (NaN/Inf mark the clamp) |
    // 4 bake bound (P1), scale code: the memory is the box at 1 / 2^code of the canvas
    // resolution (K13)).
    memory_meta: vec4<u32>,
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
// A seamless loop's start, which its end cross-fades into, for the image (7)
// and the clip a fade is leaving (16): the same file, a second stream, so the
// same rect and encoding. A 1×1 transparent texture otherwise.
@group(0) @binding(7) var image_seam_tex: texture_2d<f32>;
@group(0) @binding(16) var image_from_seam_tex: texture_2d<f32>;
// Binding 7 (the old depth map) folded into 11.
// The layer's memory (shader-memory K1–K2), sized to `layer.layer_box`: last frame's
// inside `update()`, this frame's inside `effect()`. A 1×1 zero texture without one.
@group(0) @binding(8) var feedback_tex: texture_2d<f32>;
// The layer's bake (shader-memory P1, `fn prepare`), sized to `layer.layer_box`, mipped:
// read it with `sample_prepared`. A 1×1 transparent texture without one.
@group(0) @binding(9) var prepared_tex: texture_2d<f32>;
// The layer's 64 slots (K12, `fn tick`), 64×1 `Rgba32Float`, read with `textureLoad`
// only. A 1×1 zero texture without them.
@group(0) @binding(10) var slots_tex: texture_2d<f32>;
// The wall bundle: 0 the lit crop, 1 the dark photo, 2 depth + structure tensor,
// 3 relief (`.r`, signed; other channels 0).
@group(0) @binding(11) var surface_tex: texture_2d_array<f32>;
// The show's conditioning maps, one layer per catalog index (`MAP_*`).
@group(0) @binding(12) var conditioning_tex: texture_2d_array<f32>;
// Signed distance to each target shape, half the canvas resolution.
@group(0) @binding(13) var sdf_atlas: texture_2d_array<f32>;
// The layer's soft image: what `sample_image` returns (or the effect's own
// `fn blur_source`), drawn canvas-sized with a mip chain each frame, for layers whose
// effect calls `sample_image_blur`. A 1×1 transparent texture otherwise.
@group(0) @binding(14) var image_soft_tex: texture_2d<f32>;
// A 64×64 blue-noise tile, four independent channels (`blue_noise`).
@group(0) @binding(15) var noise_tex: texture_2d<f32>;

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

// An integrated dial (descriptor `"integrate"`, shader-memory D1): ∫ value · d(clock),
// accumulated by the engine from the dial's final per-frame value, so a phase built on
// it moves smoothly while the dial is ridden (`time × speed` jumps instead). The
// clock is transport seconds or bars (`"clock"`); with `"wrap"` it arrives modulo
// that period. `f_param(i)` still reads the dial itself. Calling it on a dial without
// `integrate` is a load error.
fn i_param(i: u32) -> f32 {
    let v = layer.params_i[i >> 2u];
    let lane = i & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

// The layer's memory at canvas uv (shader-memory K2): what `fn update(uv)` wrote.
// Inside `update` it is last frame's picture, inside `effect` this frame's. Linear,
// explicit LOD (legal in branches, at displaced uvs: a neighbour, a drift, a far
// point are all this one call). 0 outside the layer's box. Calling it in an effect
// without `fn update(uv: vec2<f32>) -> vec4<f32>` is a load error.
fn sample_feedback(uv: vec2<f32>) -> vec4<f32> {
    let b = layer.layer_box;
    let local = (uv - b.xy) / max(b.zw - b.xy, vec2<f32>(1e-6));
    if ((layer.memory_meta.z & 1u) == 0u || any(local < vec2<f32>(0.0)) || any(local > vec2<f32>(1.0))) {
        return vec4<f32>(0.0);
    }
    return textureSampleLevel(feedback_tex, image_sampler, local, 0.0);
}

// One memory texel exactly (`textureLoad`, no filtering), for automata: `texel` in
// memory texels from the box's top-left corner. 0 outside the memory or without one.
// Your own texel inside `update`:
//   `vec2<i32>(floor((uv - layer.layer_box.xy) / feedback_texel()))`.
fn load_feedback(texel: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(feedback_tex));
    if ((layer.memory_meta.z & 1u) == 0u || any(texel < vec2<i32>(0)) || any(texel >= size)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(feedback_tex, texel, 0);
}

// One memory texel's size in canvas uv (K13): a canvas pixel at full scale, 2 or 4
// at ½ or ¼ (`"memory": {"scale"}`). Step neighbour taps by it so a 3×3 stencil
// means the same at any scale. The memory box is a whole number of texels.
fn feedback_texel() -> vec2<f32> {
    return f32(1u << min(layer.memory_meta.w, 2u)) / max(state.resolution.xy, vec2<f32>(1.0));
}

// Which update of the frame is running, counted back from its last (K13): set by
// `fs_update` from the draw's instance, 0 everywhere else (so in `effect()`).
var<private> _memory_back: u32;

// The layer's bake (shader-memory P1) at canvas uv: what `fn prepare(uv)` returned
// there, computed once per (shader, box, surface) off the frame loop and shared by both
// legs. `blur` is a feature size in canvas heights like the surface readers' (0 = one
// bilinear tap; > 0 = a 4-tap B-spline at the nearest whole mip level). 0 outside the
// layer's box; a layer whose first bake is still running doesn't draw at all. Explicit
// LOD (legal in branches, at displaced uvs). Calling it in an effect without
// `fn prepare(uv: vec2<f32>) -> vec4<f32>` is a load error.
fn sample_prepared(uv: vec2<f32>, blur: f32) -> vec4<f32> {
    let b = layer.layer_box;
    let size = max(b.zw - b.xy, vec2<f32>(1e-6));
    let local = (uv - b.xy) / size;
    if ((layer.memory_meta.z & 4u) == 0u || any(local < vec2<f32>(0.0)) || any(local > vec2<f32>(1.0))) {
        return vec4<f32>(0.0);
    }
    // Level 0 is one texel per canvas pixel over the box.
    return _soft_read(prepared_tex, local, size.y, blur);
}

// The layer's memory at canvas uv, blurred: `sample_feedback` at a feature size.
// `blur` is in canvas heights like the surface readers' (0 = `sample_feedback`
// itself; > 0 = eight taps at any size, and the size sweeps without steps, as in
// `sample_image_blur`). The memory's mips are remade after every update, so inside
// `update` this is last frame's (or the step before's) picture and inside `effect`
// this frame's, like `sample_feedback`. So an `update` that writes any function of
// the image (its light over a threshold, its edges) makes `effect` able to read that
// function blurred. A memory whose effect calls this keeps a mip chain (a third more
// memory, a few small passes per step); the blur tops out at 128 memory texels. 0
// outside the box.
fn sample_feedback_blur(uv: vec2<f32>, blur: f32) -> vec4<f32> {
    let b = layer.layer_box;
    let size = max(b.zw - b.xy, vec2<f32>(1e-6));
    let local = (uv - b.xy) / size;
    if ((layer.memory_meta.z & 1u) == 0u || any(local < vec2<f32>(0.0)) || any(local > vec2<f32>(1.0))) {
        return vec4<f32>(0.0);
    }
    return _soft_sweep(feedback_tex, local, size.y, blur);
}

// Updates since the memory was last cleared (a new layer, a changed effect, box or
// memory shape, the operator's Clear): 0 on the first, so an effect can seed itself.
// Counts steps: with `"steps": 4` the first frame's updates read 0, 1, 2, 3, and
// `effect()` reads its frame's last update's age.
fn feedback_age() -> u32 {
    return layer.memory_meta.x - min(_memory_back, layer.memory_meta.x);
}

// K6: what an update writes is never NaN/Inf and stays within ±65 000, so one bad
// frame can't poison the memory. NaN/Inf read as 0, or as the clamp while an
// offscreen run diagnoses the memory (`--still`'s `memory_stats`: "blew up").
// Tested on the bits, which a fast-math compiler can't assume away.
fn _memory_sanitize(v: vec4<f32>) -> vec4<f32> {
    let bad = (bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u);
    let mark = select(0.0, 65000.0, (layer.memory_meta.z & 2u) != 0u);
    return select(clamp(v, vec4<f32>(-65000.0), vec4<f32>(65000.0)), vec4<f32>(mark), bad);
}

// One of the layer's 64 slots (shader-memory K12): what `fn tick(i)` returned for slot
// `i`. Inside `tick` last frame's value, everywhere else (update, effect) this frame's.
// Exact (`textureLoad` on `Rgba32Float`): a counter adding 1 a frame stays a whole
// number up to 2^24. 0 past slot 63. Calling it in an effect without
// `fn tick(i: u32) -> vec4<f32>` is a load error.
fn slot(i: u32) -> vec4<f32> {
    if (i >= textureDimensions(slots_tex).x) {
        return vec4<f32>(0.0);
    }
    return textureLoad(slots_tex, vec2<i32>(i32(i), 0), 0);
}

// Ticks since the slots were last cleared (a new layer, a changed effect, the
// operator's Clear): 0 on the first, so `tick` can seed itself. `effect()` reads the
// age its frame's tick saw.
fn slots_age() -> u32 {
    return layer.memory_meta.y;
}

// K12's sanitizer (K6's rule for f32): what a tick writes is never NaN/Inf, and stays
// within ±1e30, so one bad frame can't poison the slots and a later multiply has
// headroom before it overflows. Not ±65 000: a counter or a position in pixels must
// pass that.
fn _slots_sanitize(v: vec4<f32>) -> vec4<f32> {
    let bad = (bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u);
    return select(clamp(v, vec4<f32>(-1.0e30), vec4<f32>(1.0e30)), vec4<f32>(0.0), bad);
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
    let mode = u32(info.x);
    if (mode > 1u) {
        return _clip_tap_folded(tex, local, info, mode);
    }
    let inside = all(local >= vec2<f32>(0.0)) && all(local <= vec2<f32>(1.0));
    if (mode == 0u || !inside) {
        return vec4<f32>(0.0);
    }
    return _clip_read(tex, local, info.y);
}

// `fit: "mirror"` / `rotate` (rare, so one test covers both): the box is one copy
// of a mirror tiling, and a quarter turn reads the image transposed. A mirror's
// blend (`mirror_blend`, the fraction of `info.x`) overlaps the pair's two copies
// by that much of the image at their centre seam: within `blend / 2` of it a pixel
// mixes in its reflection across the seam, linearly from 1:1 on the seam to none at
// the band's edge. Both copies read the same strip there, so the seam is continuous,
// and the weights sum to one, so its brightness holds. Past the pair's outer edges
// it mirrors hard, so the edges stay the clip's own. Only band pixels pay a second tap.
fn _clip_tap_folded(tex: texture_2d<f32>, local_in: vec2<f32>, info: vec4<f32>, mode: u32) -> vec4<f32> {
    let axes = vec2<bool>((mode & 2u) != 0u, (mode & 4u) != 0u);
    let blend = fract(info.x);
    if (blend <= 0.0 || !any(axes)) {
        let folded = 1.0 - abs(local_in - 2.0 * floor(local_in * 0.5) - 1.0);
        let local = select(local_in, folded, axes);
        if (!(all(local >= vec2<f32>(0.0)) && all(local <= vec2<f32>(1.0)))) {
            return vec4<f32>(0.0);
        }
        return _clip_read_turned(tex, local, mode, info.y);
    }
    // The one mirrored axis, as a mask; along it the pair spans `2 - blend` images.
    let m = select(vec2<f32>(0.0), vec2<f32>(1.0), axes);
    let span = 2.0 - blend;
    let x = dot(local_in, m);
    let q = span - abs(x - 2.0 * span * floor(x / (2.0 * span)) - span);
    let g = min(q, span - q);
    let at = local_in + m * (g - x);
    if (!(all(at >= vec2<f32>(0.0)) && all(at <= vec2<f32>(1.0)))) {
        return vec4<f32>(0.0);
    }
    let own = _clip_read_turned(tex, at, mode, info.y);
    // Distance from the centre seam, in image widths.
    let e = 0.5 * span - g;
    if (e >= 0.5 * blend) {
        return own;
    }
    let mirrored = at + m * (span - 2.0 * g);
    let other = _clip_read_turned(tex, mirrored, mode, info.y);
    return mix(own, other, 0.5 - e / blend);
}

// A folded read at `local` in the rect's axes: a flip under a mirror runs the
// image backwards inside each copy (`IMAGE_READ_FLIP_*`), then a quarter turn
// reads it transposed.
fn _clip_read_turned(tex: texture_2d<f32>, local: vec2<f32>, mode: u32, encoding: f32) -> vec4<f32> {
    let v = select(local, 1.0 - local, vec2<bool>((mode & 16u) != 0u, (mode & 32u) != 0u));
    return _clip_read(tex, select(v, v.yx, (mode & 8u) != 0u), encoding);
}

// One read of an image at `local` (0..1 across it), decoded to premultiplied
// linear RGBA by its encoding (`info.y`).
fn _clip_read(tex: texture_2d<f32>, local: vec2<f32>, encoding: f32) -> vec4<f32> {
    let t = textureSampleLevel(tex, image_sampler, local, 0.0);
    if (encoding > 0.5) {
        if (encoding > 1.5) {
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

// A seamless loop mixes its end and its start in linear light (two projectors'
// worth of light adding, no mid-fade dip). The second read happens only during
// the fade: `layer.seam` is uniform, so between fades a clip costs one tap.
fn _clip_to(uv: vec2<f32>) -> vec4<f32> {
    let c = _clip_tap(image_tex, uv, layer.image_box, layer.image_meta);
    if (layer.seam.x <= 0.0) {
        return c;
    }
    return mix(c, _clip_tap(image_seam_tex, uv, layer.image_box, layer.image_meta), layer.seam.x);
}

fn _clip_from(uv: vec2<f32>) -> vec4<f32> {
    let c = _clip_tap(image_from_tex, uv, layer.image_from_box, layer.image_from_meta);
    if (layer.seam.y <= 0.0) {
        return c;
    }
    return mix(c, _clip_tap(image_from_seam_tex, uv, layer.image_from_box, layer.image_from_meta), layer.seam.y);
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
//   1 add, 4 lighten, 5 screen, 6 multiply: through the layer blend of the same
//     name (`_blend_over`): the first half fades the old picture into the two
//     combined that way, the second half fades that into the new one. Add is a
//     bloom (both at full light mid-fade), multiply a dip through what they share.
//     A layer entering or leaving has nothing to combine with: it blooms (add,
//     lighten, screen) or dips through black (multiply).
//   2 luma: a dissolve scheduled by brightness, the bright parts crossing
//     first and the shadows last. Brightness-neutral like alpha: on a clip
//     change each pixel is one mix of the two pictures keyed on the brighter
//     of them, and a layer entering or leaving moves its highlights first
//     both ways, so one leaving and one arriving trade light in step. (It
//     once brought the new picture's highlights in while sending the old
//     one's shadows first: on dark textures both were gone mid-fade.)
//   3 black: a dip through black, the old picture out over the first 40%,
//     black for the middle 20%, the new one in over the last 40%.
const _LUMA_SOFT = 0.25;
const _FADE_MULTIPLY = 6u;

// `b` over `a` the way a layer blends over the ones before it (`scene.rs::BlendMode`;
// the fixed-function states in `gpu::effect_shader::blend_state`, keep them equal),
// premultiplied; add is the default. Multiply is the plain product: the layer
// formula `a·b + a·(1 − αb)` for an opaque `b`, but where a picture is empty a fade
// dips (as a layer entering or leaving does) instead of holding the old picture.
fn _blend_over(a: vec4<f32>, b: vec4<f32>, mode: u32) -> vec4<f32> {
    if (mode == 4u) { return max(a, b); }
    if (mode == 5u) { return b + a * (vec4<f32>(1.0) - b); }
    if (mode == _FADE_MULTIPLY) { return a * b; }
    return a + b;
}

// The fade modes that pass through a blend (1, 4, 5, 6).
fn _fades_through_blend(mode: u32) -> bool {
    return mode == 1u || mode >= 4u;
}

// `a` → `mid` over the first half of the fade, `mid` → `b` over the second.
fn _through(a: vec4<f32>, mid: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let t = layer.fade.x * 2.0;
    if (t <= 1.0) { return mix(a, mid, t); }
    return mix(mid, b, t - 1.0);
}
const _DIP_EDGE = 0.4;

// How far a pixel of brightness `l` has crossed in a luma fade: bright ones
// start at once, black ones end it.
fn _luma_crossed(l: f32) -> f32 {
    return clamp((layer.fade.x * (1.0 + _LUMA_SOFT) - (1.0 - l)) / _LUMA_SOFT, 0.0, 1.0);
}

fn _fade_in_weight(c: vec4<f32>) -> f32 {
    let m = layer.fade.x;
    let mode = u32(layer.fade.y);
    if (mode == 2u) { return _luma_crossed(_clip_luma(c)); }
    if (mode == 3u) { return clamp((m - (1.0 - _DIP_EDGE)) / _DIP_EDGE, 0.0, 1.0); }
    return m;
}

fn _fade_out_weight(c: vec4<f32>) -> f32 {
    let m = layer.fade.x;
    let mode = u32(layer.fade.y);
    if (mode == 2u) { return 1.0 - _luma_crossed(_clip_luma(c)); }
    if (mode == 3u) { return clamp(1.0 - m / _DIP_EDGE, 0.0, 1.0); }
    return 1.0 - m;
}

// A layer's clip changing: both pictures under the effect.
fn _clip_fade(uv: vec2<f32>) -> vec4<f32> {
    let a = _clip_from(uv);
    let b = _clip_to(uv);
    let mode = u32(layer.fade.y);
    if (mode == 2u) {
        return mix(a, b, _luma_crossed(max(_clip_luma(a), _clip_luma(b))));
    }
    var c: vec4<f32>;
    if (_fades_through_blend(mode)) {
        c = _through(a, _blend_over(a, b, mode), b);
    } else {
        c = a * _fade_out_weight(a) + b * _fade_in_weight(b);
    }
    return vec4<f32>(c.rgb, min(c.a, 1.0));
}

// A layer entering or leaving the scene: there is only its own output to fade
// (`fs_main` calls this after `effect()`, so a shader clip fades untouched).
fn _layer_fade(c: vec4<f32>) -> vec4<f32> {
    if (layer.fade.w < 0.5) {
        return c;
    }
    let mode = u32(layer.fade.y);
    if (_fades_through_blend(mode)) {
        let mid = select(c, vec4<f32>(0.0), mode == _FADE_MULTIPLY);
        if (layer.fade.w < 1.5) {
            return _through(vec4<f32>(0.0), mid, c);
        }
        return _through(c, mid, vec4<f32>(0.0));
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

// Where the layer's `image` has picture, in canvas uv, as (lo.xy, hi.xy): its
// placement box, except along an axis a mirror fill tiles (`fit: "mirror"`), where
// the copies run across the whole canvas. `layer.image_box` is one copy only, so
// "is there image here" tests and edge clamps bound by this instead.
fn image_extent() -> vec4<f32> {
    let b = layer.image_box;
    let lo = min(b.xy, b.zw);
    let hi = max(b.xy, b.zw);
    let mode = u32(layer.image_meta.x);
    let tiled = vec2<bool>((mode & 2u) != 0u, (mode & 4u) != 0u);
    return vec4<f32>(select(lo, min(lo, vec2<f32>(0.0)), tiled), select(hi, max(hi, vec2<f32>(1.0)), tiled));
}


// ── Surface reads (shader-memory S1–S4; contract in
//    docs/reference/render-engine.md §2.4) ───────────────────────────────────────
//
// Every reader takes canvas uv and samples at an explicit LOD, so it is legal in
// any branch and at any displaced uv. `blur` is a feature size in canvas heights:
// 0 = one bilinear tap at full resolution; > 0 = a 4-tap cubic B-spline at the mip
// level nearest that size, so sizes step by octaves (`1.0 / state.resolution.y` =
// a B-spline at full resolution). To sweep a blur smoothly, mix two reads.
// The `MAP_*` constants (the conditioning catalog, `library/conditioning_maps.json`)
// and the wall model (`wall_model.wgsl`: `wall_albedo`, …) are composed in with this
// file; their names are reserved like every function here.

const _SURFACE_LIT: i32 = 0;
const _SURFACE_DARK: i32 = 1;
const _SURFACE_GEO: i32 = 2;
const _SURFACE_RELIEF: i32 = 3;

fn _sr_bspline(v: f32) -> vec4<f32> {
    let n = vec4<f32>(1.0, 2.0, 3.0, 4.0) - v;
    let s = n * n * n;
    let x = s.x;
    let y = s.y - 4.0 * s.x;
    let z = s.z - 4.0 * s.y + 6.0 * s.x;
    return vec4<f32>(x, y, z, 6.0 - x - y - z) / 6.0;
}

// The mip level a blur reads: the nearest whole level for `blur` canvas heights on a
// texture with `texels` level-0 texels per canvas height (in its own texels, so a size
// means the same at any output resolution). The size snaps to a whole level (blur
// steps by octaves): a fractional level would make every tap trilinear, twice the
// fetches, and blend in a level whose lattice the weights weren't computed for.
fn _sr_level(blur: f32, texels: f32, levels: u32) -> f32 {
    let top = f32(levels - 1u);
    return min(round(max(0.0, log2(blur * texels))), top);
}

// A cubic B-spline as four bilinear taps (the weights trick) on a level of size `dims`
// (its real size: mips floor odd sizes, 1376 → … 43 → 21): the taps sit at `o.xz`,
// `o.yz`, `o.xw`, `o.yw`, mixed `mix(mix(s3, s2, s.x), mix(s1, s0, s.x), s.y)`.
struct _SrTaps {
    o: vec4<f32>,
    s: vec2<f32>,
};

fn _sr_taps(p: vec2<f32>, dims: vec2<f32>) -> _SrTaps {
    let texel = 1.0 / dims;
    let c = p * dims - 0.5;
    let f = fract(c);
    let i = c - f;
    let wx = _sr_bspline(f.x);
    let wy = _sr_bspline(f.y);
    let sw = vec4<f32>(wx.x + wx.y, wx.z + wx.w, wy.x + wy.y, wy.z + wy.w);
    let o = (i.xxyy + vec4<f32>(-0.5, 1.5, -0.5, 1.5) + vec4<f32>(wx.y, wx.w, wy.y, wy.w) / sw) * texel.xxyy;
    return _SrTaps(o, vec2<f32>(sw.x / (sw.x + sw.y), sw.z / (sw.z + sw.w)));
}

// A mipped 2D texture at `local` (0..1 across it) and `blur`: a bilinear tap at 0,
// else the B-spline above on the mip the size picks. `height` is the canvas heights
// the texture spans, so `blur` means the same as on the surface readers.
fn _soft_read(tex: texture_2d<f32>, local: vec2<f32>, height: f32, blur: f32) -> vec4<f32> {
    if (blur <= 0.0) {
        return textureSampleLevel(tex, image_sampler, local, 0.0);
    }
    return _soft_level(tex, local, _sr_level(blur, f32(textureDimensions(tex, 0).y) / height, textureNumLevels(tex)));
}

// The B-spline read of one whole mip level `lod`.
fn _soft_level(tex: texture_2d<f32>, local: vec2<f32>, lod: f32) -> vec4<f32> {
    let t = _sr_taps(local, vec2<f32>(textureDimensions(tex, i32(lod))));
    let s0 = textureSampleLevel(tex, image_sampler, t.o.xz, lod);
    let s1 = textureSampleLevel(tex, image_sampler, t.o.yz, lod);
    let s2 = textureSampleLevel(tex, image_sampler, t.o.xw, lod);
    let s3 = textureSampleLevel(tex, image_sampler, t.o.yw, lod);
    return mix(mix(s3, s2, t.s.x), mix(s1, s0, t.s.x), t.s.y);
}

// `_soft_read` at any size, with no steps between sizes: the B-spline reads of the two
// levels around the size, mixed (eight taps), so a dial or the music can sweep a blur.
// Under one texel the sharp tap mixes toward level 0's. For the pictures that move
// (the image, the memory); the surface readers and the bake keep whole levels.
fn _soft_sweep(tex: texture_2d<f32>, local: vec2<f32>, height: f32, blur: f32) -> vec4<f32> {
    if (blur <= 0.0) {
        return textureSampleLevel(tex, image_sampler, local, 0.0);
    }
    let px = blur * f32(textureDimensions(tex, 0).y) / height;
    if (px < 1.0) {
        return mix(textureSampleLevel(tex, image_sampler, local, 0.0), _soft_level(tex, local, 0.0), px);
    }
    let top = f32(textureNumLevels(tex) - 1u);
    let l = min(log2(px), top);
    let lo = min(floor(l), max(top - 1.0, 0.0));
    let near = _soft_level(tex, local, lo);
    if (l <= lo) {
        return near;
    }
    return mix(near, _soft_level(tex, local, lo + 1.0), l - lo);
}

// The layer's `image` at canvas uv, blurred: `sample_image` at a feature size, for
// glow, bloom, soft shadows, frosted glass, cast light. `blur` is in canvas heights
// like the surface readers' (0 = the picture at canvas resolution; > 0 = eight taps
// whatever the size, and the size sweeps without steps: a dial or the music can ride
// it). The blur is close to a Gaussian of sigma ≈ 0.75 × `blur`, and tops out at 128
// pixels.
//
// It blurs the same picture `sample_image` reads (placement, fit, a clip fade, the
// stage before, the composite for a master effect), premultiplied, transparent where
// the image isn't. An effect that defines `fn blur_source(uv: vec2<f32>) -> vec4<f32>`
// chooses the picture instead: this then blurs what that returns (the image's light
// over a threshold for a bloom, its edges, a generator's own shapes; the dials, the
// clock and every other read are available in it), drawn over the image's box, or
// over the region when the layer has no image.
//
// The engine draws that picture and its mips once a frame for a layer whose effect
// text calls this: about eight small passes and a canvas-sized texture (≈ 0.4 ms at
// 1080p on an M2, then ≈ 0.1 ms per read), nothing for a layer that doesn't. It can't
// see which branch a shader takes, so a dial that switches the blur off says so in the
// descriptor (`"gates_blur": true` on the input): while every such dial is 0 the
// picture isn't drawn, and this returns an old or empty one (scale it by the dial). On a layer whose regions each place the image in their
// own box, boxes that overlap share the picture (the later region's wins there).
// Inside `blur_source` itself, and on a layer with neither an image nor a
// `blur_source`, it is `sample_image`.
fn sample_image_blur(uv: vec2<f32>, blur: f32) -> vec4<f32> {
    if (textureDimensions(image_soft_tex, 0).x <= 1u) {
        return sample_image(uv);
    }
    return _soft_sweep(image_soft_tex, uv, 1.0, blur);
}

// Blue noise for output pixel `px` (`uv * state.resolution.xy`): four independent
// values in 0..1 from a 64×64 tile that repeats. Its error is spread evenly with no
// clumps, so it is the dither and the jitter that hides best: offset a tap count,
// break a gradient's bands, stipple. Add a per-frame offset to `px` to animate it.
fn blue_noise(px: vec2<f32>) -> vec4<f32> {
    return textureLoad(noise_tex, vec2<i32>(floor(px)) & vec2<i32>(63), 0);
}

// One array layer at `blur`: a bilinear tap at 0, else the B-spline above on the mip
// the size picks.
fn _sr_read(tex: texture_2d_array<f32>, uv: vec2<f32>, slice: i32, blur: f32) -> vec4<f32> {
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    if (blur <= 0.0) {
        return textureSampleLevel(tex, image_sampler, p, slice, 0.0);
    }
    let lod = _sr_level(blur, f32(textureDimensions(tex, 0).y), textureNumLevels(tex));
    let t = _sr_taps(p, vec2<f32>(textureDimensions(tex, i32(lod))));
    let s0 = textureSampleLevel(tex, image_sampler, t.o.xz, slice, lod);
    let s1 = textureSampleLevel(tex, image_sampler, t.o.yz, slice, lod);
    let s2 = textureSampleLevel(tex, image_sampler, t.o.xw, slice, lod);
    let s3 = textureSampleLevel(tex, image_sampler, t.o.yw, slice, lod);
    return mix(mix(s3, s2, t.s.x), mix(s1, s0, t.s.x), t.s.y);
}

// The photo layers hold (value × w, w), w = the region union's weight, so a blurred
// read is a normalized blur: sky beside a roofline never bleeds into the wall's tone.
fn _sr_photo(slice: i32, uv: vec2<f32>, blur: f32) -> vec3<f32> {
    let t = _sr_read(surface_tex, uv, slice, blur);
    return t.rgb / max(t.a, 1e-4);
}

fn depth_bound() -> bool {
    return state.depth_bound > 0.5;
}

fn relief_bound() -> bool {
    return state.surface_flags.w != 0u;
}

fn surface_dark_bound() -> bool {
    return state.surface_flags.y != 0u;
}

fn conditioning_bound(map: u32) -> bool {
    return map < 32u && ((state.surface_flags.x >> map) & 1u) != 0u;
}

// The lit crop (the projector's white on the wall), linear light.
fn surface_lit(uv: vec2<f32>, blur: f32) -> vec3<f32> {
    return _sr_photo(_SURFACE_LIT, uv, blur);
}

// The dark photo (the wall at show time), raised to the lit crop's mean brightness;
// `surface_lit` when the pack has only one photo (`surface_dark_bound()`).
fn surface_dark(uv: vec2<f32>, blur: f32) -> vec3<f32> {
    return _sr_photo(_SURFACE_DARK, uv, blur);
}

// Where light reads: ~1 on a typical lit patch, more on pale stone, ~0 on sky,
// glass, voids and dark slate. The wall model's own albedo of the lit crop.
fn surface_albedo(uv: vec2<f32>, blur: f32) -> vec3<f32> {
    let dials = WallDials(vec4<f32>(1.0), vec4<f32>(0.0, state.wall.y, state.wall.z, 0.0));
    return wall_albedo(surface_lit(uv, blur), max(state.wall.x, 1e-3), dials);
}

// The depth map: 1 = the nearest surface, 0 = no surface; 0 everywhere without one
// (`depth_bound()`). Never gate "is there a wall here" on it: use `surface_coverage`.
fn surface_depth(uv: vec2<f32>, blur: f32) -> f32 {
    return _sr_read(surface_tex, uv, _SURFACE_GEO, blur).r;
}

// The wall's fine relief against a local smooth base, signed: +1 proud of the wall
// (cornice, sill, lettering), −1 recessed (window reveal, joint), 0 flat wall, off the
// surface or cropped foreground. Normalised over the wall, so it spans the whole ±1.
// 16-bit float, so its gradient holds up (raking light, cast shadows); a blurred read
// averages the sign away on fine detail. 0 everywhere without one (`relief_bound()`).
fn surface_relief(uv: vec2<f32>, blur: f32) -> f32 {
    return _sr_read(surface_tex, uv, _SURFACE_RELIEF, blur).r;
}

// The wall's grain from the lit crop's structure tensor: (dir.xy, coherence 0..1,
// edge strength 0..1). `dir` runs along the grain (mortar lines, planks, carvings),
// measured in canvas heights: `uv + f.xy * d` moves d canvas heights along it (x is
// already scaled by height / width). Its sign is arbitrary. Coherence is 0 where no
// direction wins (blank plaster, noise) and 1 on a clean line; read it with a blur,
// since one pixel always has a single direction.
fn surface_flow(uv: vec2<f32>, blur: f32) -> vec4<f32> {
    let t = _sr_read(surface_tex, uv, _SURFACE_GEO, blur);
    let m = sqrt(t.y * t.y + t.z * t.z);
    let coherence = clamp(m / max(t.w, 1e-6), 0.0, 1.0);
    // No structure at all (no photo, a flat patch): a fixed direction, coherence 0,
    // never atan2(0, 0), which some GPUs answer with NaN.
    var along = vec2<f32>(1.0, 0.0);
    if (m > 1e-9) {
        let th = 0.5 * atan2(t.z, t.y);
        along = vec2<f32>(-sin(th), cos(th));
    }
    let dir = vec2<f32>(along.x * state.resolution.y / max(state.resolution.x, 1.0), along.y);
    return vec4<f32>(dir, coherence, 1.0 - exp(-2.0 * sqrt(max(t.w, 0.0))));
}

// A conditioning map's stored values (white = the feature); 0 when the show lacks
// it (`conditioning_bound`), except a show-filled growth slot (`growth_show_<n>`,
// `MAP_SHOW_SLOTS`): a show without it reads `growth_wall`, so an effect whose dial
// was saved on another show's curated order still grows instead of staying black.
// `MAP_SURFACE_SOFT` is sRGB-encoded, `MAP_EDGES_DIRECTION` a hue code: for
// direction use `surface_flow`.
fn conditioning(map: u32, uv: vec2<f32>, blur: f32) -> vec4<f32> {
    var m = map;
    if (!conditioning_bound(m) && m < 32u && ((MAP_SHOW_SLOTS >> m) & 1u) != 0u) {
        m = MAP_GROWTH_WALL;
    }
    if (!conditioning_bound(m)) {
        return vec4<f32>(0.0);
    }
    return _sr_read(conditioning_tex, uv, i32(m), blur);
}

// Any catalog map as one 0..1 field (white = the feature), for a dial that picks the
// map at run time (the operator's map picker, descriptor `"ui": {"picks": "map"}`):
// `conditioning_field(u32(f_param(N)), uv, blur)`. Colour-coded maps fold to the one
// number that reads as "more of the feature": `edges_direction` → edge strength (its
// brightest channel above the map's indigo floor), `depth_normals` → relief (how far
// the surface turns from facing the projector: 0 flat wall, 1 a steep moulding),
// `regions_color` → its luma (a distinct grey per region). Everything else is its red
// channel (`surface_soft` stays perceptual, like the picture). 0 when the show lacks
// the map or the index is past the catalog (a missing `growth_show_<n>` reads
// `growth_wall`, as in `conditioning`). One read of `conditioning` (blur 0: one
// tap; > 0: four).
fn conditioning_field(map: u32, uv: vec2<f32>, blur: f32) -> f32 {
    let t = conditioning(map, uv, blur);
    if (map == MAP_EDGES_DIRECTION) {
        // `align_aids.sobel_hsv` lifts every pixel to an indigo floor (blue ≈ 100/255).
        return clamp((max(t.r, max(t.g, t.b)) - 0.392) / 0.608, 0.0, 1.0);
    }
    if (map == MAP_DEPTH_NORMALS) {
        if (max(t.r, max(t.g, t.b)) < 0.02) {
            return 0.0;
        }
        let n = normalize(t.rgb * 2.0 - 1.0 + vec3<f32>(0.0, 0.0, 1e-4));
        // 1 − z is ≈ 0.001 on a flat wall and ≈ 0.02 at the 90th percentile (`fey`).
        return clamp(sqrt(max(1.0 - n.z, 0.0) * 8.0), 0.0, 1.0);
    }
    if (map == MAP_REGIONS_COLOR) {
        return dot(t.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    }
    return t.r;
}

// Surface normals (from the depth map): x right, **y up**, z toward the viewer. uv.y
// runs down, so moving along a normal is `uv + vec2(n.x, -n.y) * k`. (0, 0, 1) off
// the surface or without the map.
fn surface_normal(uv: vec2<f32>, blur: f32) -> vec3<f32> {
    let t = conditioning(MAP_DEPTH_NORMALS, uv, blur).rgb;
    let n = t * 2.0 - 1.0;
    if (max(t.r, max(t.g, t.b)) < 0.02 || dot(n, n) < 1e-4) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return normalize(n);
}

// 1 on a surface, 0 on sky and voids; 1 everywhere when the show has no
// surface mask (no depth map, or nothing in frame that isn't wall).
fn surface_coverage(uv: vec2<f32>, blur: f32) -> f32 {
    if (!conditioning_bound(MAP_SURFACE_MASK)) {
        return 1.0;
    }
    return _sr_read(conditioning_tex, uv, i32(MAP_SURFACE_MASK), blur).r;
}

// Where the wall returns light, 0..1: 1 on pale stone and typical lit wall, 0 on sky,
// voids, glass and dark slate. A soft material gate, not albedo itself: the wall
// already multiplies the light by its albedo, so multiplying again would print the
// wall's texture into the light twice. Call it to move light onto the stone
// instead of cutting it (pull a glow toward it, start growth there). ~8 taps (two
// blurred reads). 1 everywhere until the wall bundle has loaded.
// The constants are tuned once on real shows (`fey`, `kasbah_test2`), never per effect.
// Tuned 2026-11-04: dark slate, foliage, glass and sky close; mud, brick and pale
// stone stay open (pale gravel too: it does return light).
const _WALL_BLUR: f32 = 0.01;    // canvas heights (~8 px, one mip level): steps over mortar, tiles, grain
const _WALL_LO: f32 = 0.34;      // albedo luma at which the gate starts to open
const _WALL_HI: f32 = 0.66;      // … and is fully open (a typical lit patch is ~1)

fn wall_weight(uv: vec2<f32>) -> f32 {
    if (state.surface_flags.z == 0u) {
        return 1.0;
    }
    let a = dot(surface_albedo(uv, _WALL_BLUR), vec3<f32>(0.2126, 0.7152, 0.0722));
    return surface_coverage(uv, _WALL_BLUR) * smoothstep(_WALL_LO, _WALL_HI, a);
}

// Signed distance to this pass's shape edge in canvas heights: + inside, − outside.
// The shape is the region, or the layer's whole target for a merged layer and a
// stage. Reading it away from the pixel lights outside the shape, so calling it
// makes the effect full-canvas like `sample_mask` (unless `"bounds": "region"`).
fn region_sdf(uv: vec2<f32>) -> f32 {
    if (layer.sdf.z < 0.5) {
        return 1.0;
    }
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(sdf_atlas, image_sampler, p, i32(layer.sdf.x), 0.0).r;
}

// 0 at the shape's edge → 1 at its deepest point, linear (`regions_distance.png`
// is its square root); 0 outside.
fn region_inset(uv: vec2<f32>) -> f32 {
    if (layer.sdf.z < 0.5) {
        return 1.0;
    }
    return clamp(region_sdf(uv) * layer.sdf.y, 0.0, 1.0);
}

// ── Old names, kept forever ──────────────────────────────────────────────────

// The pack's depth map, bilinear (= `surface_depth(uv, 0.0)`).
fn sample_depth(uv: vec2<f32>) -> f32 {
    return surface_depth(uv, 0.0);
}

// The dark photo, premultiplied (= `surface_dark`), on every layer.
fn image_alt_bound() -> bool {
    return surface_dark_bound();
}

fn sample_image_alt(uv: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(surface_dark(uv, 0.0), 1.0);
}
