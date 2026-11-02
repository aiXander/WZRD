// The final compositor pass — everything between the composites and the
// projector, in one pass, one submit:
//
//   0. §2.8 output flip (dest space, before the LUT — `fs_main` only)
//   1. §5.14 alignment warp (dest → source via the baked offset LUT)
//   1b. §2.8 fit (the composite's rect inside warp-source space)
//   2. §5.6 promote crossfade (live × design lerped by adjust.z)
//   3. §5.4 output masters (saturation, then brightness)
//   4. §2.8 edge fade (the light dies out where the image stops)
//   5. `overlay.set` image, replacing pixels: past the masters and the fade,
//      so neither can take it off the wall
//
// Ordering is the point: alignment describes the physical install, so it sits
// *outside* both legs and outside the masters — it is never duplicated per leg
// and never copied on promote/pull.
//
// The native operator preview runs the same math through `fs_preview`
// (bottom of this file). Its target has its own size, so it can never index
// the projector-sized LUT by pixel: when it shows the program view (Align)
// it indexes by uv instead. The projector entry point `fs_main` is untouched
// by that and never sees the preview's extra bindings.
//
// Vertex stage comes from `fullscreen_vs.wgsl`, shared verbatim with
// `warp_bake.wgsl` so the two cannot disagree about the Y flip.

struct FinalPass {
    // (brightness, saturation, mix live→design, warp enable).
    // warp enable lives here rather than in the LUT contents because the
    // projector pass (warp on) and the preview blit (warp off) share a frame,
    // so a zeroed-LUT convention can't serve both — and `enabled: false`
    // becomes a uniform write instead of a rebake-to-zero.
    adjust: vec4<f32>,
    // Linear-light paint for dest pixels whose source falls outside the
    // composite. Non-black floods the physical surface with light and breaks
    // the additive thesis — an alignment aid, not a show setting.
    background: vec4<f32>,
    // §3.6 test pattern: (mode, line thickness in source uv, grid cells, _).
    // mode 0 none / 1 grid / 2 border / 3 corners / 4 white. The line
    // patterns are generated in *source* space so they warp with the content
    // and reveal misalignment against physical edges; white floods the whole
    // raster (unwarped, unmastered) for the lit surface photo.
    pattern: vec4<f32>,
    // §2.8 output transform, fit: (offset.xy, 1/scale.xy) — the composite's
    // rect inside warp-source uv. Identity (0, 0, 1, 1) = stretch.
    fit: vec4<f32>,
    // §2.8 output transform, flips: (flip_h, flip_v, _, _) as 0/1. Read by
    // `fs_main` only.
    flip: vec4<f32>,
    // §2.8 edge fade: (width in uv x, width in uv y, _, _); 0 = off.
    edge: vec4<f32>,
    // `overlay.set`: its rect in composite uv as (x, y, 1/w, 1/h), and
    // (opacity, _, _, _). Opacity 0 = none, and the image is never read.
    overlay_rect: vec4<f32>,
    overlay_mix: vec4<f32>,
};

@group(0) @binding(0) var composite_tex: texture_2d<f32>;
@group(0) @binding(1) var composite_sampler: sampler;
@group(0) @binding(2) var<uniform> uniforms: FinalPass;
@group(0) @binding(3) var design_tex: texture_2d<f32>;
// Rg32Float, sized exactly to this pass's target, holding W(x) − x in source
// uv. Read with textureLoad at the fragment's own pixel — LUT resolution
// equals output resolution, so nearest access is exact and no sampler
// filtering is involved, which is what lets a 32-bit float format stay on
// core wgpu (no `float32-filterable`).
@group(0) @binding(4) var warp_lut: texture_2d<f32>;
@group(0) @binding(5) var overlay_tex: texture_2d<f32>;

fn test_pattern(uv: vec2<f32>, mode: f32, th: f32, cells: f32) -> vec3<f32> {
    // Every mode outlines the source rectangle — that edge is the single most
    // useful thing to line up against a physical surface.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    var lit = edge < th * 1.5;

    if (mode >= 0.5 && mode < 1.5) {
        let fx = fract(uv.x * cells);
        let fy = fract(uv.y * cells);
        let dx = min(fx, 1.0 - fx) / cells;
        let dy = min(fy, 1.0 - fy) / cells;
        lit = lit || dx < th || dy < th;
    } else if (mode >= 2.5) {
        // Corner L-marks + a centre crosshair: the four points the corner
        // handles actually control, plus the thing that tells you whether the
        // middle is bulging.
        let arm = 0.12;
        let cx = min(uv.x, 1.0 - uv.x);
        let cy = min(uv.y, 1.0 - uv.y);
        lit = lit || (cx < arm && cy < th * 3.0) || (cy < arm && cx < th * 3.0);
        lit = lit
            || (abs(uv.x - 0.5) < th && abs(uv.y - 0.5) < 0.06)
            || (abs(uv.y - 0.5) < th && abs(uv.x - 0.5) < 0.06);
    }

    if (lit) {
        return vec3<f32>(1.0);
    }
    return vec3<f32>(0.0);
}

// Warp-source uv → composite uv (the `fit` rect). Outside [0,1] afterwards
// means letterbox bar / cropped away, which `shade` paints as background.
fn fit_uv(s: vec2<f32>) -> vec2<f32> {
    return (s - uniforms.fit.xy) * uniforms.fit.zw;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Flip first, in dest space, before the LUT lookup. The projector mirrors
    // its input, so wall position = M(output pixel): flipping here keeps the
    // LUT (and the Align canvas, which draws dest space) in *wall* space, so
    // toggling a flip never disturbs the operator's corners. Integer mirror
    // for the LUT texel (x → W−1−x), and the matching uv (u → 1−u, the same
    // texel centre). The LUT is sized exactly to this pass's target.
    let flip = uniforms.flip.xy > vec2<f32>(0.5);
    let dims = vec2<i32>(textureDimensions(warp_lut));
    let px = vec2<i32>(in.pos.xy);
    let dest_px = select(px, dims - vec2<i32>(1) - px, flip);
    let dest_uv = select(in.uv, vec2<f32>(1.0) - in.uv, flip);
    var off = vec2<f32>(0.0);
    if (uniforms.adjust.w > 0.5) {
        // textureLoad takes no implicit derivatives, so this branch is legal
        // regardless of the uniformity of the condition.
        off = textureLoad(warp_lut, dest_px, 0).xy;
    }
    let s = dest_uv + off;
    return shade(fit_uv(s), edge_gain(dest_uv, s));
}

// How much light survives at this pixel: 0 where the image stops, 1 from the
// fade's width inward. `dest` is the raster, `s` warp-source uv.
//
// The image stops at whichever comes first of the raster's edge and the
// content rect's (corners pulled in, letterbox bars). Taking the nearer edge per
// axis keeps the common case, where the two coincide, one ramp rather than two
// multiplied. `s` is compared in its own uv, so a keystone scales that side's
// ramp with the content.
//
// The S-curve is shaped in encoded values, then decoded with gamma 2.2 to the
// linear light this pass writes (the swapchain re-encodes it). What hides an
// edge is how soft it looks: an S in linear light rises steeply to the eye at
// its dark end, so matching this softness takes it about three times the width,
// and that extra width is image lost.
fn edge_gain(dest: vec2<f32>, s: vec2<f32>) -> f32 {
    let width = uniforms.edge.xy;
    if (width.x <= 0.0 || uniforms.pattern.x > 0.5) {
        return 1.0;
    }
    let lo = uniforms.fit.xy;
    let hi = lo + 1.0 / uniforms.fit.zw;
    let d = min(min(dest, 1.0 - dest), min(s - lo, hi - s));
    let t = clamp(d / width, vec2<f32>(0.0), vec2<f32>(1.0));
    let a = t * t * (3.0 - 2.0 * t);
    return pow(a.x * a.y, 2.2);
}

// `overlay.set`: the image replaces what's under it instead of adding light, so
// its dark pixels stay dark over a bright layer. `uv` is composite uv, so it warps
// with the content and stays put on the wall. A LOD-0 read needs no derivatives,
// so it's legal after `shade`'s non-uniform early return.
fn over_overlay(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let opacity = uniforms.overlay_mix.x;
    if (opacity <= 0.0) {
        return rgb;
    }
    let t = (uv - uniforms.overlay_rect.xy) * uniforms.overlay_rect.zw;
    if (any(t < vec2<f32>(0.0)) || any(t > vec2<f32>(1.0))) {
        return rgb;
    }
    let image = textureSampleLevel(overlay_tex, composite_sampler, t, 0.0);
    return mix(rgb, image.rgb, image.a * opacity);
}

// Everything after the warp lookup: promote mix, test pattern, masters, edge
// fade, out-of-source background, overlay. Shared by the projector and the preview.
fn shade(uv: vec2<f32>, edge: f32) -> vec4<f32> {
    let inside = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;

    // Sampled unconditionally (the sampler clamps) so the textureSample
    // calls stay in uniform control flow — the out-of-bounds decision is
    // applied at the very end instead.
    var c = textureSample(composite_tex, composite_sampler, uv);
    // §5.6 promote crossfade — 0 outside a fade, ramped 0→1 while promoting.
    // The design composite is read only during a fade: a branch on a
    // uniform keeps the sample in uniform control flow and saves one full
    // read per output pixel the rest of the time.
    if (uniforms.adjust.z > 0.0) {
        let c_design = textureSample(design_tex, composite_sampler, uv);
        c = mix(c, c_design, uniforms.adjust.z);
    }
    if (uniforms.pattern.x > 0.5 && uniforms.pattern.x < 3.5) {
        c = vec4<f32>(
            test_pattern(uv, uniforms.pattern.x, uniforms.pattern.y, uniforms.pattern.z),
            1.0,
        );
    }

    // Saturation as a lerp from luma, then brightness. Order matters only for
    // readability — both are linear operations on linear-light values.
    let luma = dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    var rgb = mix(vec3<f32>(luma), c.rgb, uniforms.adjust.y) * uniforms.adjust.x;
    // Clipped first: the projector can't emit overdrive, and fading it would
    // push the visible ramp toward the edge on the hottest content.
    if (edge < 1.0) {
        rgb = min(rgb, vec3<f32>(1.0)) * edge;
    }

    // White test pattern: every pixel the projector can light, at full
    // output — no warp rect, no masters, no background. Decided last so the
    // samples above stay in uniform control flow.
    if (uniforms.pattern.x > 3.5) {
        return vec4<f32>(1.0);
    }
    if (!inside) {
        return vec4<f32>(uniforms.background.rgb, 1.0);
    }
    return vec4<f32>(over_overlay(rgb, uv), c.a);
}

// ---------- native preview (docs/TODO/native-preview-underlay.md D2–D4) ----------
//
// Group 1 is bound only by the preview pipeline. Core Animation can only
// alpha-over HTML on top of the native view, so any image blending a room
// needs (Prepare's photo under the light, Align's dimmed underlay) happens
// here, in linear light: light adds to reflected light on the real wall.

struct PreviewExtra {
    // (dim, photo_weight, light_weight, _)
    weights: vec4<f32>,
    // (amount 0..1, the wall's linear luminance where light lands, enabled,
    // the room photo's gain): when enabled, `projected_on_surface` replaces
    // the two weights.
    surface: vec4<f32>,
};

// What an audience sees: a matte wall lit by the room and by the projector.
//
//   wall = reflectance × projector + reflectance × room        (linear light)
//
// Two photos, two jobs, so the two sliders stay independent:
//
//   reflectance  the wall's: always the bright crop (the darkened photo
//            is histogram-processed, not a measurement). Divided by the wall's
//            luminance under the regions, so a typical lit patch sends the light
//            back 1:1 (exposure adapted to the projection); cracks swallow light,
//            pale stone throws it back, a tinted wall tints it.
//   room     the wall under room light: the baked dark ↔ lit photo × its gain.
//            The room adds light; it never changes how the projection reflects.
//   amount   blends from the ideal black screen (0: exactly what the projector
//            is sent) to the full model (1), and scales the room with it.
//
// `sent` clips first: the projector can't emit the composite's overdrive, so
// that never reaches the wall. The total then rolls off instead of clipping per
// channel, which would turn saturated light pale on bright patches.
const SURFACE_ALBEDO_MAX: f32 = 2.5; // brightest patch vs a typical one
const SURFACE_SHOULDER: f32 = 0.3; // the top of the range the roll-off claims at amount 1
fn projected_on_surface(light: vec3<f32>, room_photo: vec3<f32>, reflectance: vec3<f32>, amount: f32, wall_luma: f32, room_gain: f32) -> vec3<f32> {
    let sent = min(light, vec3<f32>(1.0));
    let albedo = clamp(reflectance / wall_luma, vec3<f32>(0.0), vec3<f32>(SURFACE_ALBEDO_MAX));
    let reflected = sent * mix(vec3<f32>(1.0), albedo, amount);
    let room = room_photo * (room_gain * amount);
    return wall_shoulder(reflected + room, amount);
}

// Identity below the knee; above it the brightest channel eases toward 1 and the
// other two scale with it, which keeps the hue. Callers guarantee amount > 0.
fn wall_shoulder(c: vec3<f32>, amount: f32) -> vec3<f32> {
    let peak = max(c.r, max(c.g, c.b));
    let span = SURFACE_SHOULDER * amount;
    let knee = 1.0 - span;
    if (peak <= knee) {
        return c;
    }
    return c * (knee + span * (1.0 - exp((knee - peak) / span))) / peak;
}

// The photo the room term shows (`pack.json` `surface`, or the baked dark ↔ lit
// mix) and the wall's reflectance (`surface_lit`, else `surface`). Rgba8UnormSrgb,
// so samples are already linear; a 1×1 black texture when the pack has none.
@group(1) @binding(0) var photo_tex: texture_2d<f32>;
@group(1) @binding(1) var<uniform> preview: PreviewExtra;
@group(1) @binding(2) var reflect_tex: texture_2d<f32>;

@fragment
fn fs_preview(in: VsOut) -> @location(0) vec4<f32> {
    var off = vec2<f32>(0.0);
    if (uniforms.adjust.w > 0.5) {
        // The preview target is not the LUT's size: index by uv. Nearest
        // texel of a projector-res LUT is plenty for a monitor.
        let dims = vec2<f32>(textureDimensions(warp_lut));
        let texel = clamp(floor(in.uv * dims), vec2<f32>(0.0), dims - 1.0);
        off = textureLoad(warp_lut, vec2<i32>(texel), 0).xy;
    }
    // Fit applies here too; the flip does not — the program view shows wall
    // space, like the Align canvas drawn over it.
    let s = in.uv + off;
    let uv = fit_uv(s);
    let light = shade(uv, edge_gain(in.uv, s));
    let w = preview.weights;
    let model = preview.surface.z > 0.5;
    // No wall in this view (Perform's default): no photo read at all. A branch
    // on a uniform keeps the samples below in uniform control flow.
    if ((model && preview.surface.x <= 0.0) || (!model && w.y <= 0.0)) {
        return vec4<f32>(light.rgb * select(w.z, 1.0, model) * w.x, 1.0);
    }
    // Masked to the source rect so the clamped edge doesn't smear into the
    // background.
    let inside = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    let photo = select(
        vec3<f32>(0.0),
        textureSample(photo_tex, composite_sampler, uv).rgb,
        inside,
    );
    if (model) {
        let reflectance = select(
            vec3<f32>(0.0),
            textureSample(reflect_tex, composite_sampler, uv).rgb,
            inside,
        );
        let rgb = projected_on_surface(light.rgb, photo, reflectance, preview.surface.x, preview.surface.y, preview.surface.w);
        return vec4<f32>(rgb * w.x, 1.0);
    }
    return vec4<f32>((light.rgb * w.z + photo * w.y) * w.x, 1.0);
}
