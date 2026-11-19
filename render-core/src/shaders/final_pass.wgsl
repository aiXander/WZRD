// The final compositor pass — everything between the composites and the
// projector, in one pass, one submit:
//
//   0. §2.8 output flip (dest space, before the LUT — `fs_main` only)
//   1. §5.14 alignment warp (dest → source via the baked offset LUT)
//   1b. §2.8 fit (the composite's rect inside warp-source space)
//   2. §5.6 promote crossfade (live × design lerped by adjust.z)
//   3. §5.4 output masters (saturation, then brightness)
//   3b. Wall correction master: light ÷ the wall's albedo^strength
//      (`wall_compensate`, wall_model.wgsl); never on a test pattern
//   4. §2.8 edge fade (the light dies out where the image stops)
//   5. `overlay.set` image, replacing pixels: past the masters, the correction
//      and the fade, so none of them can take it off the wall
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
    // mode 0 none / 1 grid / 2 border / 3 corners / 4 white / 5 black. The line
    // patterns are generated in *source* space so they warp with the content
    // and reveal misalignment against physical edges; white floods the whole
    // raster (unwarped, unmastered) for the lit surface photo, black blanks it.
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
    // Wall correction: (strength 0..1, the wall's luminance under the regions,
    // albedo_max, reflectance_contrast). Strength 0 = off, and `wall_tex` is never read.
    wall: vec4<f32>,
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
// The blurred reflectance photo the correction divides by (`correction_photo`),
// in composite uv; Rgba8UnormSrgb, so samples are linear. 1×1 black without one.
@group(0) @binding(6) var wall_tex: texture_2d<f32>;

// The Wall correction master. A LOD-0 read needs no derivatives, so it's legal
// after `shade`'s branches.
fn wall_correct(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let w = uniforms.wall;
    let reflectance = textureSampleLevel(wall_tex, composite_sampler, uv, 0.0).rgb;
    let dials = WallDials(vec4<f32>(1.0), vec4<f32>(0.0, w.z, w.w, 0.0));
    return wall_compensate(rgb, reflectance, w.x, max(w.y, 1e-3), dials);
}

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
    // Alignment aids stay uncorrected: they are lined up against the real wall.
    if (uniforms.wall.x > 0.0 && uniforms.pattern.x < 0.5) {
        rgb = wall_correct(rgb, uv);
    }
    // Clipped first: the projector can't emit overdrive, and fading it would
    // push the visible ramp toward the edge on the hottest content.
    if (edge < 1.0) {
        rgb = min(rgb, vec3<f32>(1.0)) * edge;
    }

    // White / black test patterns: every pixel the projector can light, at
    // full output or none — no warp rect, no masters, no background, no
    // overlay. Decided last so the samples above stay in uniform control flow.
    if (uniforms.pattern.x > 4.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    if (uniforms.pattern.x > 3.5) {
        return vec4<f32>(1.0);
    }
    if (!inside) {
        return vec4<f32>(uniforms.background.rgb, 1.0);
    }
    return vec4<f32>(over_overlay(rgb, uv), c.a);
}

// ---------- LED link ----------
//
// The colour tap's first step (`led_out.rs`): the picture after the promote
// crossfade and before everything else in this file (masters, Wall
// correction, edge fade, overlay, test patterns, warp, fit), box-averaged
// into a 256 x 144 target. A second pass there averages that 8 x 8 into the
// 32 x 18 grid. Two steps because a 32 x 18 target is one GPU tile: all the
// reads of a 1080p composite then run on one core (measured: 3 ms, as much
// as the composite itself). It reads `adjust.z` and nothing else of the
// uniform: the masters travel to the LEDs in their own message.

// The mean of `tex` over the cell of size `cell` (uv) centred on `uv`:
// `n x n` bilinear taps spread evenly, close enough together (at most two
// texels apart, up to 32 taps an axis) that every texel of the cell counts.
fn led_cell_mean(tex: texture_2d<f32>, uv: vec2<f32>, cell: vec2<f32>) -> vec3<f32> {
    let texels = vec2<f32>(textureDimensions(tex)) * cell;
    let n = vec2<i32>(clamp(ceil(texels * 0.5), vec2<f32>(1.0), vec2<f32>(32.0)));
    let lo = uv - cell * 0.5;
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < n.y; y++) {
        for (var x = 0; x < n.x; x++) {
            let at = lo + (vec2<f32>(f32(x), f32(y)) + 0.5) / vec2<f32>(n) * cell;
            sum += textureSampleLevel(tex, composite_sampler, at, 0.0).rgb;
        }
    }
    return sum / f32(n.x * n.y);
}

@fragment
fn fs_led(in: VsOut) -> @location(0) vec4<f32> {
    // One fragment per cell of the tap's first target (`led_out.rs` `MID_W` x `MID_H`).
    let cell = vec2<f32>(1.0 / 256.0, 1.0 / 144.0);
    var c = led_cell_mean(composite_tex, in.uv, cell);
    if (uniforms.adjust.z > 0.0) {
        c = mix(c, led_cell_mean(design_tex, in.uv, cell), uniforms.adjust.z);
    }
    return vec4<f32>(c, 1.0);
}

// ---------- native preview ----------
//
// Group 1 is bound only by the preview pipeline. Core Animation can only
// alpha-over HTML on top of the native view, so any image blending a room
// needs (the Show monitors' photo under the light, Align's dimmed underlay) happens
// here, in linear light: light adds to reflected light on the real wall.

struct PreviewExtra {
    // (dim, photo_weight, light_weight, _)
    weights: vec4<f32>,
    // (amount 0..1, the wall's linear luminance where light lands, enabled,
    // the room photo's gain): when enabled, the wall model (`wall_model.wgsl`,
    // prepended by `gpu.rs`) replaces the two weights.
    surface: vec4<f32>,
    dials: WallDials,
};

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
    // No wall in this view (the default): no photo read at all. A branch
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
        let amount = preview.surface.x;
        let sent = wall_sent(light.rgb, amount, preview.dials);
        let rgb = wall_seen(sent, photo, reflectance, amount, preview.surface.y, preview.surface.w, preview.dials);
        return vec4<f32>(rgb * w.x, 1.0);
    }
    return vec4<f32>((light.rgb * w.z + photo * w.y) * w.x, 1.0);
}
