//! wgpu state: output target (window surface or offscreen), device, queue,
//! mask-atlas texture, pipelines.
//!
//! Phase 3 widens what Phase 2 had:
//!
//! - Two uniforms instead of one — a per-frame `FrameState` (time, audio,
//!   transport phase) shared by every layer, and a per-layer
//!   `LayerParams` (effect_id, slice, scalar / colour slots).
//! - A pipeline cache keyed by effect "pipeline_key" (D15). Built-ins share
//!   one pipeline; each user-authored WGSL effect gets its own.
//! - A WGSL composer that stitches `prelude + effect_body + main` so user
//!   code only writes `fn effect(uv, mask) -> vec4<f32>`.
//!
//! The compositor (`compositor/`) owns the pass plan and ticks
//! `FrameState` each frame; this file just exposes the bricks.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::effects::{MAX_COLOR_PARAMS, MAX_SCALAR_PARAMS};
use crate::pack::LoadedPack;

mod effect_shader;
mod preview;

pub(crate) use effect_shader::build_effect_pipeline;
pub use effect_shader::{
    compose_shader, explain_error, lib_module_names, lib_sources, line_origin, parse_effect, prelude_newlines, BodyError, EffectPipeline,
    EffectSource, LineOrigin, ParsedEffect, ShaderRefusal,
};
pub(crate) use preview::wall_luma;
pub use preview::{
    Downscaler, FilePreviewUniforms, PreviewDraw, PreviewExtraUniforms, PreviewInput, PreviewTarget, THUMB_FORMAT,
};
use preview::*;

/// Format for the offscreen composite buffer.
///
/// `Rgba16Float` is the right home for true additive stacks: contributions
/// can overshoot 1.0 without banding, and the swapchain (sRGB UNORM) clamps
/// + gamma-encodes on the final write — which is exactly what "white soup"
/// looks like on a physical projector (architecture review v1 #1 + #11).
pub const COMPOSITE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const PRELUDE_WGSL: &str = include_str!("shaders/effect_prelude.wgsl");
const MAIN_WGSL: &str = include_str!("shaders/effect_main.wgsl");
/// `fs_update`, appended only to an effect that defines `fn update(uv)` (shader-memory K1).
const UPDATE_WGSL: &str = include_str!("shaders/effect_update.wgsl");
/// `fs_tick`, appended only to an effect that defines `fn tick(i)` (shader-memory K12).
const TICK_WGSL: &str = include_str!("shaders/effect_tick.wgsl");
/// `fs_prepare`, appended only to an effect that defines `fn prepare(uv)` (shader-memory P1).
const PREPARE_WGSL: &str = include_str!("shaders/effect_prepare.wgsl");
/// `fs_soften` for an effect with its own `fn blur_source` (what `sample_image_blur` blurs).
const BLUR_SOURCE_WGSL: &str = include_str!("shaders/effect_blur_source.wgsl");
/// A bake's mip chain (`prepare.rs`).
pub(crate) const PREPARE_MIPS_WGSL: &str = include_str!("shaders/prepare_mips.wgsl");
/// `fs_soften`: a layer's `image` into its soft image (`sample_image_blur`, [`crate::mips::SoftImage`]).
const SOFTEN_WGSL: &str = include_str!("shaders/effect_soften.wgsl");
/// The blue-noise tile `blue_noise()` reads (binding 15): 64×64 RGBA8, four
/// independent void-and-cluster channels (`scripts/blue_noise.py` makes it).
const BLUE_NOISE: &[u8] = include_bytes!("shaders/blue_noise_64.rgba8");
const BLUE_NOISE_SIZE: u32 = 64;
const BUILTIN_BODY_WGSL: &str = include_str!("shaders/builtin_effects.wgsl");
/// Shared by the final pass and the warp bake so the two can't drift on the
/// dest-uv convention (a Y-flip mismatch renders as a mirrored warp).
const FULLSCREEN_VS_WGSL: &str = include_str!("shaders/fullscreen_vs.wgsl");
const FINAL_PASS_WGSL: &str = include_str!("shaders/final_pass.wgsl");
const WARP_BAKE_WGSL: &str = include_str!("shaders/warp_bake.wgsl");
const DOWNSCALE_WGSL: &str = include_str!("shaders/downscale.wgsl");
/// Studio file preview (P1) — one media file, contain-fit, no leg.
const FILE_PREVIEW_WGSL: &str = include_str!("shaders/file_preview.wgsl");
/// The preview's dark↔lit wall photo, baked on slider change.
const PHOTO_BLEND_WGSL: &str = include_str!("shaders/photo_blend.wgsl");

/// Uniform-array bound on §5.14 warp handles. Mirrored by `MAX_POINTS` in
/// `alignment.rs` and by the `MAX_POINTS` const in `warp_bake.wgsl` — all
/// three must agree.
pub const MAX_WARP_POINTS: usize = 64;

/// The warp LUT format. `Rg32Float` is **core-renderable** — only *blending*
/// it would need the optional `float32-blendable` feature, and the bake pass
/// doesn't blend — and it is read with `textureLoad` only, so
/// `float32-filterable` isn't needed either. Both matter: CLAUDE.md pins this
/// crate to `Features::empty()`.
pub const WARP_LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

/// Prepend the shared vertex stage to an output-side fragment shader.
/// The final pass with the wall model it calls (`wall_model.wgsl`).
fn final_pass_shader() -> String {
    compose_output_shader(&format!("{}\n{FINAL_PASS_WGSL}", crate::wall_model::WALL_MODEL_WGSL))
}

pub(crate) fn compose_output_shader(fragment_src: &str) -> String {
    let mut s = String::with_capacity(FULLSCREEN_VS_WGSL.len() + fragment_src.len() + 1);
    s.push_str(FULLSCREEN_VS_WGSL);
    s.push('\n');
    s.push_str(fragment_src);
    s
}

/// Pipeline cache key for the bundled built-in effects. User effects get
/// content- or path-derived keys (see `effects::EffectKind::User`).
pub const BUILTIN_PIPELINE_KEY: &str = "builtin";

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FrameStateGpu {
    pub time: f32,
    pub bar_phase: f32,
    pub beat_phase: f32,
    pub bpm: f32,
    pub audio_low: f32,
    pub audio_mid: f32,
    pub audio_high: f32,
    pub onset_low: f32,
    pub onset_mid: f32,
    pub onset_high: f32,
    /// 1 when the plan's pack has a depth map (`depth_bound()` in the prelude).
    /// Sits where the first of two padding scalars was: the prelude mirrors it.
    pub depth_bound: f32,
    /// Transport seconds advanced this frame, ≤ 1/15 (shader-memory K8): 0 when
    /// paused, and then no memory update runs. Sits where the second padding scalar was.
    pub dt: f32,
    pub resolution: [f32; 4],
    /// (conditioning maps present: one bit per catalog index, dark photo bound,
    /// wall bundle loaded, relief map bound) — `conditioning_bound` /
    /// `surface_dark_bound` / `relief_bound`.
    pub surface_flags: [u32; 4],
    /// (wall_luma, albedo_max, reflectance_contrast, spare) for `surface_albedo`.
    pub wall: [f32; 4],
    /// Beats played, where `time` reads seconds. Not `time · bpm / 60`: `bpm` moves while a
    /// tap is eased in, and hours of `time` turn that into beats rushing by.
    pub beats: f32,
    pub _pad: [f32; 3],
}

impl FrameStateGpu {
    pub fn zeroed(width: u32, height: u32) -> Self {
        Self {
            time: 0.0,
            bar_phase: 0.0,
            beat_phase: 0.0,
            bpm: 120.0,
            audio_low: 0.0,
            audio_mid: 0.0,
            audio_high: 0.0,
            onset_low: 0.0,
            onset_mid: 0.0,
            onset_high: 0.0,
            depth_bound: 0.0,
            dt: 0.0,
            resolution: [width as f32, height as f32, 0.0, 0.0],
            surface_flags: [0; 4],
            wall: [
                crate::wall_model::DEFAULT_WALL_LUMA,
                crate::wall_model::DEFAULT_ALBEDO_MAX,
                crate::wall_model::DEFAULT_REFLECTANCE_CONTRAST,
                0.0,
            ],
            beats: 0.0,
            _pad: [0.0; 3],
        }
    }

    /// The surface reads' fields, from what the GPU context holds now.
    pub fn with_surface(mut self, gpu: &GpuContext) -> Self {
        let f = gpu.surface.flags();
        let dials = gpu.wall_dials();
        self.depth_bound = if f.bundle.depth { 1.0 } else { 0.0 };
        self.surface_flags = [f.conditioning_bits, f.bundle.dark as u32, f.bundle.loaded as u32, f.bundle.relief as u32];
        self.wall = [f.bundle.wall_luma.max(1e-3), dials.levels[1], dials.levels[2], 0.0];
        self
    }
}

/// Per-region identity within a layer's resolved selection (§5.2). Stable
/// inputs for organic variation: `region_seed` hashes the region *id* (so it
/// survives re-segmentation, D7), index/count describe the pass's position
/// in the selection, centroid/bbox locate the region in uv space.
#[derive(Debug, Clone, Copy)]
pub struct RegionIdentity {
    /// Stable per-region random in [0, 1) — FNV-1a of the region id.
    pub region_seed: f32,
    pub region_index: u32,
    pub region_count: u32,
    pub centroid_uv: [f32; 2],
    /// (min_x, min_y, max_x, max_y), uv space.
    pub bbox_uv: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct LayerParamsGpu {
    pub slice: u32,
    pub effect_id: u32,
    pub region_index: u32,
    pub region_count: u32,
    pub region_seed: f32,
    /// Operator layer fader — see `LayerOpacity` in the compositor.
    pub opacity: f32,
    pub centroid_uv: [f32; 2],
    pub bbox_uv: [f32; 4],
    /// `MAX_SCALAR_PARAMS` (32) scalar slots packed as eight vec4 lanes.
    pub params_f: [[f32; 4]; MAX_SCALAR_PARAMS / 4],
    pub params_c: [[f32; 4]; MAX_COLOR_PARAMS],
    /// C5 image placement rect, uv (min_x, min_y, max_x, max_y).
    pub image_box: [f32; 4],
    /// (bound, encoding, 1 / box width, 1 / box height) — see
    /// `ImageEncoding`; the reciprocals spare `sample_image` a divide per tap.
    pub image_meta: [f32; 4],
    /// A clip fade's outgoing image: its placement rect + (bound, encoding,
    /// reciprocals), the same two vectors as above.
    pub image_from_box: [f32; 4],
    pub image_from_meta: [f32; 4],
    /// (mix 0..1, mode, image fading 0|1, layer 0 | 1 entering | 2 leaving) —
    /// see `_clip_fade` / `_layer_fade` in the prelude.
    pub fade: [f32; 4],
    /// The pass's shape in the SDF atlas: (slice, 1 / deepest, landed, _) —
    /// `region_sdf` / `region_inset` ([`crate::surface::SurfaceGpu::sdf_params`]).
    pub sdf: [f32; 4],
    /// The `@bypass` override, 0..1 dry: at 1 `fs_main` returns the pass's `image` (times
    /// the mask) instead of calling `effect()`, so a bypassed stage hands its input on;
    /// between, it mixes that input back into the effect's output.
    pub bypass: f32,
    /// The layer's blend's alpha handling, [`crate::scene::BlendMode::alpha_code`].
    pub blend_alpha: f32,
    /// Seamless loops (`ClipWindow::seam`): how far the image's end has
    /// cross-faded into its start (binding 7), and the same for a clip fade's
    /// outgoing image (binding 16); 0 = no second read. Also pads the next
    /// field (an array of vec4) to the 16 bytes WGSL aligns it to.
    pub seam: [f32; 2],
    /// shader-memory D1: integrated dials, parallel to `params_f` (`i_param`).
    pub params_i: [[f32; 4]; MAX_SCALAR_PARAMS / 4],
    /// shader-memory K4: the uv rect the layer's memory covers (`sample_feedback`).
    pub layer_box: [f32; 4],
    /// (updates since the last clear, slots age (Phase 4), flags (`MEMORY_BOUND`,
    /// `MEMORY_DIAGNOSE`), scale code (Phase 4)).
    pub memory_meta: [u32; 4],
}

/// `memory_meta[2]` bit: the pass has a memory (`sample_feedback` reads it).
pub const MEMORY_BOUND: u32 = 1;
/// `memory_meta[2]` bit: an offscreen diagnosis runs (`--still`'s `memory_stats`), so
/// the update sanitizer marks NaN/Inf as the clamp instead of zeroing them.
pub const MEMORY_DIAGNOSE: u32 = 2;
/// `memory_meta[2]` bit: the pass's bake is bound (shader-memory P1, `sample_prepared`).
pub const PREPARED_BOUND: u32 = 4;

/// The (bound, encoding, reciprocals) vector for a bound image.
/// Where a bound image lands: its uv rect (a flipped axis runs backwards) and
/// how `sample_image` reads it (`IMAGE_*` bits, 0 = plainly).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageRect {
    pub uv: [f32; 4],
    pub mode: u32,
    /// Under a mirror mode: the copies' overlap as a fraction of the image (< 0.5),
    /// carried in the fractional part of the meta's mode float.
    pub blend: f32,
}

/// The rect is one copy of a mirror tiling along x: past its edges the image
/// repeats, mirrored each time.
pub const IMAGE_MIRROR_X: u32 = 2;
/// The same along y.
pub const IMAGE_MIRROR_Y: u32 = 4;
/// The image's axes are swapped inside the rect (a quarter turn, with a flip).
pub const IMAGE_TRANSPOSE: u32 = 8;
/// Along a mirror's x axis: each copy reads the image backwards (a flip under a
/// mirror, whose symmetric pair an inverted rect can't flip).
pub const IMAGE_READ_FLIP_X: u32 = 16;
/// The same along y.
pub const IMAGE_READ_FLIP_Y: u32 = 32;

impl From<[f32; 4]> for ImageRect {
    fn from(uv: [f32; 4]) -> Self {
        Self { uv, mode: 0, blend: 0.0 }
    }
}

fn bound_image_meta(rect: ImageRect, encoding: ImageEncoding) -> [f32; 4] {
    let [x0, y0, x1, y1] = rect.uv;
    [
        // Bound (bit 0) + the read mode: small integers, exact in an f32; a
        // mirror's blend (< 1) rides in the fraction, which `u32()` drops.
        (1 | rect.mode) as f32 + rect.blend,
        encoding.as_f32(),
        // Signed: a flipped box has its min edge past its max edge, and
        // `sample_image`'s local coordinate runs backwards over it.
        1.0 / (x1 - x0).abs().max(1e-6).copysign(x1 - x0),
        1.0 / (y1 - y0).abs().max(1e-6).copysign(y1 - y0),
    ]
}

impl LayerParamsGpu {
    pub fn build(
        slice: u32,
        effect_id: u32,
        identity: &RegionIdentity,
        scalars: &[f32],
        colors: &[[f32; 4]],
    ) -> Self {
        let mut params_f = [[0.0f32; 4]; MAX_SCALAR_PARAMS / 4];
        for (i, v) in scalars.iter().enumerate().take(MAX_SCALAR_PARAMS) {
            params_f[i / 4][i % 4] = *v;
        }
        let mut params_c = [[0.0f32; 4]; MAX_COLOR_PARAMS];
        for (i, c) in colors.iter().enumerate().take(MAX_COLOR_PARAMS) {
            params_c[i] = *c;
        }
        Self {
            slice,
            effect_id,
            region_index: identity.region_index,
            region_count: identity.region_count,
            region_seed: identity.region_seed,
            opacity: 1.0,
            centroid_uv: identity.centroid_uv,
            bbox_uv: identity.bbox_uv,
            params_f,
            params_c,
            image_box: [0.0, 0.0, 1.0, 1.0],
            image_meta: [0.0; 4],
            image_from_box: [0.0, 0.0, 1.0, 1.0],
            image_from_meta: [0.0; 4],
            fade: [0.0; 4],
            sdf: [0.0; 4],
            bypass: 0.0,
            blend_alpha: 0.0,
            seam: [0.0; 2],
            params_i: [[0.0; 4]; MAX_SCALAR_PARAMS / 4],
            layer_box: [0.0, 0.0, 1.0, 1.0],
            memory_meta: [0; 4],
        }
    }

    /// The layer's slots (shader-memory K12): `slots_age()`, the age this frame's tick
    /// saw. Call after [`Self::with_memory`], which resets the lane.
    pub fn with_slots(mut self, age: u32) -> Self {
        self.memory_meta[1] = age;
        self
    }

    /// The layer's memory: its box, the age its frame's last update sees (an earlier
    /// step of the frame reads it minus the steps after it, K13), and its scale code
    /// (`MemoryShape::scale_code`: `feedback_texel`).
    pub fn with_memory(mut self, layer_box: [f32; 4], age: u32, diagnose: bool, scale_code: u32) -> Self {
        self.layer_box = layer_box;
        self.memory_meta = [age, 0, MEMORY_BOUND | if diagnose { MEMORY_DIAGNOSE } else { 0 }, scale_code];
        self
    }

    /// The layer's bake is bound (shader-memory P1): `sample_prepared` reads binding 9
    /// over `layer_box` (the same box as a memory's, K4). Call after [`Self::with_memory`].
    pub fn with_prepared(mut self, layer_box: [f32; 4]) -> Self {
        self.layer_box = layer_box;
        self.memory_meta[2] |= PREPARED_BOUND;
        self
    }

    /// Bind this pass's image: placement rect (uv) + texel encoding.
    pub fn with_image(mut self, rect: impl Into<ImageRect>, encoding: ImageEncoding) -> Self {
        let rect = rect.into();
        self.image_box = rect.uv;
        self.image_meta = bound_image_meta(rect, encoding);
        self
    }

    /// This pass is mid clip fade: `from` is the outgoing image's rect +
    /// encoding (`None` = fading in from nothing).
    pub fn with_fade(mut self, from: Option<(ImageRect, ImageEncoding)>, mix: f32, mode: u32) -> Self {
        self.image_from_meta = [0.0; 4];
        if let Some((rect, encoding)) = from {
            self.image_from_box = rect.uv;
            self.image_from_meta = bound_image_meta(rect, encoding);
        }
        self.fade = [mix, mode as f32, 1.0, 0.0];
        self
    }

    /// This whole layer is fading: entering the scene, or leaving it.
    pub fn with_layer_fade(mut self, mix: f32, mode: u32, leaving: bool) -> Self {
        self.fade = [mix, mode as f32, 0.0, if leaving { 2.0 } else { 1.0 }];
        self
    }
}

/// How `sample_image` must interpret the texels of a bound image. The
/// texture *format* already handles sRGB decode for stills and plain HAP;
/// HAP Q's scaled YCoCg needs a colour convert in the shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageEncoding {
    /// sRGB-format texture, straight alpha (PNG/JPEG stills, HAP, HAP Alpha).
    Rgba,
    /// Scaled YCoCg in a non-sRGB BC3 texture (HAP Q).
    YCoCg,
    /// Linear light, premultiplied: a chain stage's output.
    Premultiplied,
}

impl ImageEncoding {
    fn as_f32(self) -> f32 {
        match self {
            ImageEncoding::Rgba => 0.0,
            ImageEncoding::YCoCg => 1.0,
            ImageEncoding::Premultiplied => 2.0,
        }
    }
}

/// Final-pass uniform. The calibration matrix that used to live here is gone:
/// since §5.14 the warp is consumed at *bake* time out of the offset LUT, not
/// re-derived per frame, so what's left is the per-frame operator state.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FinalPassUniforms {
    /// §5.4 output masters + §5.6 promote mix + §5.14 warp enable:
    /// (brightness, saturation, mix live→design, warp). Applied in the final
    /// pass — the composites stay un-mastered; the projector output is
    /// scaled here, and the operator preview applies each leg's own masters
    /// (`core/preview.rs`).
    pub adjust: [f32; 4],
    /// §5.14 out-of-source paint, linear light.
    pub background: [f32; 4],
    /// §3.6 test pattern: (mode, thickness in source uv, grid cells, _).
    pub pattern: [f32; 4],
    /// §2.8 output transform, `fit`: the composite's rect inside warp-source
    /// uv as (offset.x, offset.y, 1/scale.x, 1/scale.y) — composite uv is
    /// `(s − offset) / scale`. Applied after the warp, by both `fs_main` and
    /// `fs_preview`; identity is (0, 0, 1, 1).
    pub fit: [f32; 4],
    /// §2.8 output transform, flips: (flip_h, flip_v, _, _) as 0/1. Applied
    /// in dest space *before* the LUT lookup, by `fs_main` only — the
    /// program view shows wall space.
    pub flip: [f32; 4],
    /// §2.8 edge fade: (width in uv x, width in uv y, _, _), 0 = off. See
    /// [`Self::with_edge_fade`].
    pub edge: [f32; 4],
    /// `overlay.set` rect in composite uv: (x, y, 1/w, 1/h), so image uv is
    /// `(uv - xy) * zw`. Read only while `overlay_mix.x > 0`.
    pub overlay_rect: [f32; 4],
    /// (opacity, _, _, _); 0 = no overlay, no texture read.
    pub overlay_mix: [f32; 4],
    /// The Wall correction master: (strength 0..1, wall luminance, albedo_max,
    /// reflectance_contrast). Strength 0 = off, no texture read. See
    /// [`Self::with_wall_correction`].
    pub wall: [f32; 4],
}

impl FinalPassUniforms {
    pub fn new(brightness: f32, saturation: f32, mix: f32) -> Self {
        Self {
            adjust: [brightness, saturation, mix, 0.0],
            background: [0.0, 0.0, 0.0, 1.0],
            pattern: [0.0, 0.0, 0.0, 0.0],
            fit: [0.0, 0.0, 1.0, 1.0],
            flip: [0.0; 4],
            edge: [0.0; 4],
            overlay_rect: [0.0; 4],
            overlay_mix: [0.0; 4],
            wall: [0.0; 4],
        }
    }

    /// The Wall correction master (`wall_compensate`): `strength` 0 leaves every pixel
    /// as today. `wall` is [`GpuContext::wall_correction_inputs`]; None = no photo to
    /// divide by, so the master is inert.
    pub fn with_wall_correction(mut self, strength: f32, wall: Option<[f32; 3]>) -> Self {
        if let Some([luma, albedo_max, contrast]) = wall.filter(|_| strength > 0.0) {
            self.wall = [strength.min(1.0), luma, albedo_max, contrast];
        }
        self
    }

    /// The `overlay.set` image, drawn over everything else: `Overlay::uniforms`.
    pub fn with_overlay(mut self, overlay: Option<([f32; 4], f32)>) -> Self {
        if let Some((rect, opacity)) = overlay {
            self.overlay_rect = rect;
            self.overlay_mix = [opacity, 0.0, 0.0, 0.0];
        }
        self
    }

    /// §2.8 edge fade: `fraction` of `mean(w, h)` on a target of `size` px, so
    /// the ramp is equally wide on both axes and doesn't depend on resolution.
    pub fn with_edge_fade(mut self, fraction: f32, size: (u32, u32)) -> Self {
        let (w, h) = (size.0 as f32, size.1 as f32);
        if fraction > 0.0 && w > 0.0 && h > 0.0 {
            let px = fraction.min(crate::alignment::MAX_EDGE_FADE) * (w + h) * 0.5;
            self.edge = [px / w, px / h, 0.0, 0.0];
        }
        self
    }

    /// §2.8 output transform: mirror flags plus the fit rect from
    /// [`crate::alignment::fit_rect`] as `(scale, offset)`.
    pub fn with_output_transform(
        mut self,
        flip_h: bool,
        flip_v: bool,
        (scale, offset): ([f32; 2], [f32; 2]),
    ) -> Self {
        self.flip = [flip_h as u8 as f32, flip_v as u8 as f32, 0.0, 0.0];
        self.fit = [
            offset[0],
            offset[1],
            1.0 / scale[0].max(1e-6),
            1.0 / scale[1].max(1e-6),
        ];
        self
    }

    /// Neutral masters, no crossfade, no warp — the preview blit's baseline.
    pub fn identity() -> Self {
        Self::new(1.0, 1.0, 0.0)
    }

    pub fn with_warp(mut self, enabled: bool, background: [f32; 3]) -> Self {
        self.adjust[3] = if enabled { 1.0 } else { 0.0 };
        self.background = [background[0], background[1], background[2], 1.0];
        self
    }

    pub fn with_pattern(mut self, mode: f32, thickness: f32, cells: f32) -> Self {
        self.pattern = [mode, thickness, cells, 0.0];
        self
    }
}

/// Bake-pass uniform: the projective base plus every handle's dest position,
/// inverse radius and solved coefficient. ~2 KB, well inside the default
/// 64 KB uniform binding limit, and written only when the alignment changes.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct WarpBakeUniforms {
    /// dest → source, three rows padded to vec4 for std140.
    pub h_inv: [[f32; 4]; 3],
    /// (handle count, _, _, _)
    pub counts: [u32; 4],
    /// (dest.x, dest.y, 1/radius, _)
    pub points: [[f32; 4]; MAX_WARP_POINTS],
    /// (w.x, w.y, _, _)
    pub weights: [[f32; 4]; MAX_WARP_POINTS],
}

impl WarpBakeUniforms {
    /// Identity base, no handles — a LUT of zeros.
    pub fn zeroed() -> Self {
        let mut u: Self = Zeroable::zeroed();
        u.h_inv = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        u
    }
}

/// §5.6 — which leg a preview/readback consumer samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Leg {
    Live,
    Design,
}

impl Leg {
    /// The wire name (`"live"` | `"design"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Leg::Live => "live",
            Leg::Design => "design",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "live" => Some(Leg::Live),
            "design" => Some(Leg::Design),
            _ => None,
        }
    }
}

/// §5.14 — the baked offset LUT plus everything needed to refill it.
///
/// Sized exactly to the projector swapchain so the final pass can index it by
/// framebuffer pixel with `textureLoad` (exact, unfiltered, no sampler). A
/// resize recreates it and marks it dirty; the rebake is encoded into the same
/// frame encoder ahead of the final pass, so there is no window in which the
/// final pass could sample a LUT of the wrong size.
pub struct WarpTarget {
    /// The view is what gets bound; the texture is sized for `owned_bytes`.
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    /// Set on creation and on every resize; cleared once a bake is encoded.
    /// Alignment *edits* mark dirty on `AlignmentState` instead — this flag is
    /// only about the texture having been (re)allocated with junk in it.
    ///
    /// A `Cell` so encoding a frame stays a `&self` operation: `redraw` holds
    /// the swapchain frame (borrowed from `GpuContext`) across the whole
    /// encode, and a `&mut self` here would fight it for no benefit.
    needs_bake: std::cell::Cell<bool>,
}

/// Offscreen output format: what a Metal/Vulkan swapchain picks (the first
/// sRGB format), so the final pass compiles and costs the same as on a
/// window.
const OFFSCREEN_OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;
/// Submits allowed in flight offscreen — the swapchain's
/// `desired_maximum_frame_latency`.
const OFFSCREEN_FRAME_LATENCY: usize = 2;
/// The projector swapchain queues **one** frame ahead of the screen: what a
/// tick reads (audio, knobs) reaches the wall one vsync after it, not two
/// (Metal: 2 drawables instead of 3, ~16.7 ms less at 60 Hz). The cost is no
/// slack — a frame that misses its vsync shows as a repeat instead of being
/// absorbed by the queue; GPU p95 is 2–5 ms of a 16.7 ms frame. The bench
/// keeps 2 in flight ([`OFFSCREEN_FRAME_LATENCY`]): its numbers are
/// throughput, and draining every frame lets the GPU downclock.
/// `WZRD_FRAME_LATENCY=2` restores the old queue (A/B on the wall, or a
/// fallback if a heavy show stutters at 1); read once per window configure.
const PROJECTOR_FRAME_LATENCY: u32 = 1;

fn projector_frame_latency() -> u32 {
    match std::env::var("WZRD_FRAME_LATENCY").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
        Some(n @ 1..=3) => {
            log::info!("projector swapchain frame latency {n} (WZRD_FRAME_LATENCY)");
            n
        }
        Some(n) => {
            log::warn!("WZRD_FRAME_LATENCY={n} outside 1..=3, using {PROJECTOR_FRAME_LATENCY}");
            PROJECTOR_FRAME_LATENCY
        }
        None => PROJECTOR_FRAME_LATENCY,
    }
}
/// The native preview shares the render thread on the laptop's own display
/// (a different vsync clock): its acquire must never wait, so it keeps 2.
const PREVIEW_FRAME_LATENCY: u32 = 2;

/// The native preview's present mode: one that never waits for the laptop's
/// vsync. A queue depth alone doesn't stop the wait: wgpu's Metal surface
/// turns `nextDrawable`'s timeout off, so under FIFO, once the render thread
/// (paced by the projector, or by `pace_frame`) runs even slightly faster than
/// the laptop display, or WindowServer skips a composite, every drawable is
/// queued and `preview.present` blocks the frame until the laptop's next
/// vblank (a 30 ms `preview.present` spike in the app; on a 60 Hz projector
/// it can cost the wall a repeated frame). macOS: `Immediate` (display sync
/// off; the window is composited, so a newer drawable replaces the queued one
/// instead of waiting, no tearing). Elsewhere: `Mailbox` when offered (Vulkan,
/// same semantics), else FIFO as before. `WZRD_PREVIEW_VSYNC=1` keeps FIFO (A/B).
fn preview_present_mode(available: &[wgpu::PresentMode]) -> wgpu::PresentMode {
    if std::env::var("WZRD_PREVIEW_VSYNC").is_ok_and(|v| v.trim() == "1") {
        log::info!("preview present mode FIFO (WZRD_PREVIEW_VSYNC=1)");
        return wgpu::PresentMode::AutoVsync;
    }
    let preferred = if cfg!(target_os = "macos") { wgpu::PresentMode::Immediate } else { wgpu::PresentMode::Mailbox };
    if available.contains(&preferred) {
        preferred
    } else {
        wgpu::PresentMode::AutoVsync
    }
}

/// The projector final pass's destination.
enum Output {
    /// A window swapchain (winit / Tauri hosts).
    Window(wgpu::Surface<'static>),
    /// No window (perf-monitor PM3 `--bench`).
    Offscreen(OffscreenOutput),
}

struct OffscreenOutput {
    texture: wgpu::Texture,
    /// Shared with the acquired [`OutputFrame`] (a refcount bump per frame,
    /// no allocation), so a frame in hand borrows nothing from the context
    /// and `Core` can tick its legs *after* `acquire` (§4 #9).
    view: Arc<wgpu::TextureView>,
    /// Submits that drew into it and may still be on the GPU, oldest first.
    /// Without a swapchain nothing else stops the CPU from queueing
    /// unbounded work, and an uncapped bench would measure the queue.
    in_flight: RefCell<VecDeque<wgpu::SubmissionIndex>>,
    /// `--paced`: the virtual vsync period and the next tick.
    vsync: Option<(Duration, Cell<Option<Instant>>)>,
}

impl OffscreenOutput {
    fn new(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, vsync_hz: Option<f64>) -> Self {
        let (texture, view) = create_offscreen_output(device, config);
        Self {
            texture,
            view: Arc::new(view),
            in_flight: RefCell::new(VecDeque::new()),
            vsync: vsync_hz
                .filter(|hz| *hz > 0.0)
                .map(|hz| (Duration::from_secs_f64(1.0 / hz), Cell::new(None))),
        }
    }

    fn resize(&mut self, device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) {
        let (texture, view) = create_offscreen_output(device, config);
        self.texture = texture;
        self.view = Arc::new(view);
    }

    /// Block until this frame may start drawing: the in-flight cap, then
    /// (paced) the next vsync tick on a fixed grid — a late frame snaps to
    /// the next tick, as a real swapchain would.
    ///
    /// `timed` (the perf GPU timer samples this frame): wait for the queue
    /// to drain first, so the frame runs **alone** on the GPU. With two
    /// frames in flight Apple's GPU starts a frame's first pass while the
    /// previous frame is still drawing, and the per-submit span then
    /// counts that wait — measured: smoke 3.9 ms at two in flight, 6.4 ms
    /// at three, 2.4 ms isolated, at an identical 2.6 ms/frame throughput.
    /// Untimed frames keep the queue full, so the GPU stays clocked up
    /// (draining *every* frame lets it downclock: 4.5 ms).
    fn wait_turn(&self, device: &wgpu::Device, timed: bool) {
        let cap = if timed { 1 } else { OFFSCREEN_FRAME_LATENCY };
        let mut q = self.in_flight.borrow_mut();
        while q.len() >= cap {
            if let Some(idx) = q.pop_front() {
                let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None });
            }
        }
        drop(q);
        if let Some((period, next)) = &self.vsync {
            let now = Instant::now();
            let mut tick = next.get().unwrap_or(now);
            while tick < now {
                tick += *period;
            }
            if tick > now {
                std::thread::sleep(tick - now);
            }
            next.set(Some(tick + *period));
        }
    }
}

fn create_offscreen_output(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen output"),
        size: wgpu::Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

pub(crate) fn new_instance() -> wgpu::Instance {
    // No display handle here: every surface is created from a window target,
    // which carries its own.
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::PRIMARY;
    wgpu::Instance::new(descriptor)
}

/// A frame that got no swapchain image: wgpu's non-image
/// [`wgpu::CurrentSurfaceTexture`] outcomes. The host decides what to do
/// (`Lost`/`Outdated`: reconfigure at the current size; the rest: skip).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireError {
    Lost,
    Outdated,
    Timeout,
    /// Metal reports an occluded window here instead of stalling in
    /// `nextDrawable` for a second; hosts skip the swapchain earlier (§3.1),
    /// so this is only the race with a window that just got covered.
    Occluded,
    /// A validation error an error scope caught. None is pushed on this
    /// path, so wgpu's uncaptured-error handler normally fires first.
    Validation,
}

/// Split `get_current_texture`'s outcome. A `Suboptimal` image still draws:
/// a resize reconfigures on its own path.
fn acquired(current: wgpu::CurrentSurfaceTexture) -> Result<wgpu::SurfaceTexture, AcquireError> {
    use wgpu::CurrentSurfaceTexture as C;
    match current {
        C::Success(frame) | C::Suboptimal(frame) => Ok(frame),
        C::Lost => Err(AcquireError::Lost),
        C::Outdated => Err(AcquireError::Outdated),
        C::Timeout => Err(AcquireError::Timeout),
        C::Occluded => Err(AcquireError::Occluded),
        C::Validation => Err(AcquireError::Validation),
    }
}

/// One acquired output frame (see [`GpuContext::acquire_output`]). Owns
/// what it needs — it borrows nothing from the `GpuContext`, so the
/// caller can mutate the rest of its state between acquire and present.
pub enum OutputFrame {
    Swapchain {
        frame: wgpu::SurfaceTexture,
        view: wgpu::TextureView,
    },
    Offscreen {
        view: Arc<wgpu::TextureView>,
    },
}

impl OutputFrame {
    pub fn view(&self) -> &wgpu::TextureView {
        match self {
            OutputFrame::Swapchain { view, .. } => view,
            OutputFrame::Offscreen { view } => view,
        }
    }
}

pub struct GpuContext {
    /// Kept so additional surfaces (the preview) can be created against the
    /// same instance/adapter the device came from.
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    /// Where the projector final pass lands — the window's swapchain, or
    /// (perf-monitor PM3 `--bench`) an offscreen texture. See [`Output`].
    output: Output,
    /// The output's format + size. For a window it's the live swapchain
    /// configuration; offscreen only `format`/`width`/`height` mean anything.
    pub surface_config: wgpu::SurfaceConfiguration,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// The device's error + device-lost handling ([`crate::gpu_guard`]).
    pub guard: std::sync::Arc<crate::gpu_guard::GpuGuard>,
    /// Whether the device was created with `TEXTURE_COMPRESSION_BC` (HAP
    /// clips need it; stills don't).
    pub bc_supported: bool,
    /// Whether the device was created with `TIMESTAMP_QUERY` (perf PM2 GPU
    /// columns) — only when asked for *and* offered.
    pub timestamps_supported: bool,

    /// Attached/detached by the host at runtime (None headless / pre-attach).
    pub preview: Option<PreviewTarget>,
    /// `overlay.set`'s image, bound by the final pass; 1×1 transparent until one
    /// arrives.
    overlay_texture: wgpu::Texture,
    overlay_view: wgpu::TextureView,
    /// The Wall correction master's photo (`set_correction_photo`), bound by every
    /// final-pass group; 1×1 black until then, and `has_correction_photo` false.
    correction_texture: wgpu::Texture,
    correction_view: wgpu::TextureView,
    has_correction_photo: bool,
    /// The pack's surface photo for the preview's photo weight and wall model;
    /// 1×1 black until `set_surface_photo`.
    photo_texture: wgpu::Texture,
    photo_view: wgpu::TextureView,
    /// The photo's mean linear luminance (the shine-through model's albedo
    /// reference); 0.18 until a photo is set.
    photo_wall_luma: f32,
    wall_dials: crate::wall_model::WallDials,
    /// Moves when the wall dials change: part of the bakes' surface version (P3).
    wall_version: u64,
    wall_room_level: f32,
    /// `set_surface_photo_lit`; None = the pack has no bright crop.
    photo_blend: Option<PhotoBlend>,
    /// `set_preview_lit`: how far the shown wall is from dark (0) to lit (1).
    photo_lit_amount: f32,

    /// LIVE-leg composite — what the projector pass warps to the swapchain.
    pub composite_texture: wgpu::Texture,
    pub composite_view: wgpu::TextureView,
    /// Bound by the final pass, the preview blits and the photo blend.
    pub composite_sampler: wgpu::Sampler,
    pub composite_width: u32,
    pub composite_height: u32,

    /// §5.6 DESIGN-leg composite — the scratchpad target, rendered on demand
    /// only. `None` in single-leg (headless) mode, where memory stays what
    /// it was pre-two-deck.
    pub design_texture: Option<wgpu::Texture>,
    pub design_view: Option<wgpu::TextureView>,

    /// Grown in place by edge-fade bakes (`land_feather`); the view is what binds.
    pub mask_atlas: wgpu::Texture,
    pub mask_atlas_view: wgpu::TextureView,
    pub mask_sampler: wgpu::Sampler,

    /// C5 image input: the shared bilinear clamp sampler, and the 1×1
    /// transparent texture every pass without an image binds in slot 4.
    pub image_sampler: wgpu::Sampler,
    pub dummy_image_view: wgpu::TextureView,
    /// Binding 10 without slots: 1×1 `Rgba32Float` zero (`slot(i)` reads 0).
    pub dummy_slots_view: wgpu::TextureView,
    /// Binding 15: the blue-noise tile (`blue_noise`).
    noise_view: wgpu::TextureView,
    /// The halving pass every engine-made mip chain runs ([`crate::mips`]).
    pub mips: crate::mips::MipPipeline,
    /// `fs_soften`: a pass's `image` into its layer's soft image (`sample_image_blur`).
    pub soften_pipeline: wgpu::RenderPipeline,
    /// Every layer's `fn prepare` bake (shader-memory P1–P3): once per process, beside
    /// the surface bundle, shared by both legs, feeds and retiring plans.
    pub bakes: crate::prepare::Bakes,
    /// A 1×1 white one-slice "atlas": a chain stage reads it as its mask, so a
    /// generator paints its whole box and only the layer's last effect is cut to
    /// the region. No shader or uniform pays for this.
    white_mask_view: wgpu::TextureView,
    /// Every region's raw mask, summed into one slice: a master effect's mask, so
    /// whatever it spreads (a glow, a blur) is cut back to the regions.
    region_union_view: wgpu::TextureView,
    /// The surface reads' textures (wall bundle, conditioning maps, region
    /// distance), bound in slots 11–13 of every layer pass ([`crate::surface`]).
    pub surface: crate::surface::SurfaceGpu,
    /// What each named feed renders into and its readers sample
    /// ([`Self::feed_target`], `feeds.rs`).
    feed_targets: HashMap<String, Arc<Mutex<crate::video::ImageSource>>>,

    pub layer_bind_group_layout: wgpu::BindGroupLayout,
    pub layer_pipeline_layout: wgpu::PipelineLayout,

    /// Pipeline cache keyed by `pipeline_key`. Built-ins share
    /// `BUILTIN_PIPELINE_KEY`; user effects each get their own slot.
    pub pipeline_cache: HashMap<String, EffectPipeline>,

    pub final_bind_group_layout: wgpu::BindGroupLayout,
    pub final_pipeline: wgpu::RenderPipeline,
    pub final_buffer: wgpu::Buffer,
    pub final_bind_group: wgpu::BindGroup,

    /// §5.14 alignment LUT + bake pipeline.
    pub warp: WarpTarget,
    /// Shared 1×1 zero LUT for passes that must not warp (the preview blit).
    /// Binding the *real* LUT there would index a projector-sized texture with
    /// preview pixel coordinates — out of bounds, and WGSL leaves the
    /// out-of-bounds `textureLoad` result implementation-defined, so it is not
    /// a portable identity fallback.
    warp_dummy_view: wgpu::TextureView,
}

impl GpuContext {
    /// `target` is anything wgpu can hang a surface on — a winit
    /// `Arc<Window>`, a tao window's raw handles, etc. — so this file has no
    /// windowing-crate dependency (app-collapse Step 1). `width`/`height`
    /// are the target's current inner size in physical pixels; a raw handle
    /// can't be queried for its size, so the host passes it in.
    ///
    /// `two_leg` (§5.6): allocate the DESIGN composite alongside the LIVE
    /// one. Headless single-leg passes `false` and stays byte-identical to
    /// the pre-two-deck engine (the homography bind group then binds the
    /// live composite to both texture slots; mix is 0).
    ///
    /// `want_timestamps`: request `TIMESTAMP_QUERY` for the perf monitor's
    /// GPU columns (if the adapter offers it). `false` keeps the feature set
    /// exactly as without PM2.
    pub async fn new(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        pack: &LoadedPack,
        two_leg: bool,
        want_timestamps: bool,
    ) -> Result<Self> {
        let instance = new_instance();
        let surface = instance
            .create_surface(target)
            .context("creating wgpu surface for window")?;
        Self::build(instance, Some(surface), width, height, None, pack, two_leg, want_timestamps).await
    }

    /// Perf-monitor PM3 `--bench`: no window and no surface — the adapter is
    /// requested with `compatible_surface: None` and the final pass renders
    /// into an offscreen `width × height` texture in the format a swapchain
    /// would pick. `vsync_hz`: `Some` = `--paced` (acquire waits for a
    /// virtual vsync, like a real swapchain); `None` = uncapped.
    pub async fn new_offscreen(
        width: u32,
        height: u32,
        vsync_hz: Option<f64>,
        pack: &LoadedPack,
        two_leg: bool,
        want_timestamps: bool,
    ) -> Result<Self> {
        Self::build(new_instance(), None, width, height, vsync_hz, pack, two_leg, want_timestamps).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn build(
        instance: wgpu::Instance,
        surface: Option<wgpu::Surface<'static>>,
        width: u32,
        height: u32,
        vsync_hz: Option<f64>,
        pack: &LoadedPack,
        two_leg: bool,
        want_timestamps: bool,
    ) -> Result<Self> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface.as_ref(),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .context("no compatible GPU adapter found")?;

        // The one exception to `Features::empty()` (gig plan D2, CLAUDE.md):
        // BC texture compression for HAP clips — requested only when the
        // adapter offers it (Apple Silicon, desktop NVIDIA/AMD/Intel all do).
        // Without it the engine runs as before and refuses HAP clips with a
        // named per-layer warning.
        let bc_supported = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        if !bc_supported {
            log::warn!("GPU adapter lacks TEXTURE_COMPRESSION_BC — HAP clips will not play");
        }
        // The second exception (perf-monitor PM2): timestamp queries for the
        // `perf` channel's per-pass GPU columns — requested only when the
        // perf monitor wants them and the adapter offers them (Apple Silicon
        // at pass boundaries; Vulkan/NVIDIA). Without it `perf.gpu` is null.
        let timestamps_supported = want_timestamps
            && adapter.features().contains(crate::gpu_timing::GpuTimer::FEATURES);
        if want_timestamps && !timestamps_supported {
            log::info!("GPU adapter lacks TIMESTAMP_QUERY — perf GPU columns stay null");
        }
        let mut required_features = wgpu::Features::empty();
        if bc_supported {
            required_features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }
        if timestamps_supported {
            required_features |= crate::gpu_timing::GpuTimer::FEATURES;
        }
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("render-core device"),
                    required_features,
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    ..Default::default()
                },
            )
            .await
            .context("requesting wgpu device")?;
        // Before anything else touches the device: a validation error must
        // log and count, never panic the render thread (§2.14).
        let guard = crate::gpu_guard::install(&device);

        let (output, surface_config) = match surface {
            Some(surface) => {
                let surface_config = window_config(&surface, &adapter, width, height, projector_frame_latency());
                surface.configure(&device, &surface_config);
                (Output::Window(surface), surface_config)
            }
            None => {
                let config = output_config(OFFSCREEN_OUTPUT_FORMAT, width, height, wgpu::CompositeAlphaMode::Opaque);
                let output = Output::Offscreen(OffscreenOutput::new(&device, &config, vsync_hz));
                (output, config)
            }
        };

        let composite_width = pack.atlas_width;
        let composite_height = pack.atlas_height;
        let (composite_texture, composite_view, composite_sampler) =
            create_composite(&device, composite_width, composite_height);

        // §5.6 design leg — a second composite of the same shape. Memory
        // doubles in two-leg mode (accepted trade in the roadmap).
        let (design_texture, design_view) = if two_leg {
            let (t, v, _) = create_composite(&device, composite_width, composite_height);
            (Some(t), Some(v))
        } else {
            (None, None)
        };

        let (mask_atlas, mask_atlas_view, mask_sampler) = upload_mask_atlas(&device, &queue, pack);

        // Trilinear since the surface reads (S3): the surface textures are mipped;
        // every other texture this samples has one mip, so nothing else changes.
        let image_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("image input sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let surface = crate::surface::SurfaceGpu::new(&device, pack);
        let dummy_image_view = create_dummy_image(&device, &queue);
        let dummy_slots_view = create_dummy_slots(&device);
        let noise_view = create_blue_noise(&device, &queue);
        let mips = crate::mips::MipPipeline::new(&device);
        let white_mask_view = create_white_mask(&device, &queue);
        let region_union_view = create_region_union(&device, &queue, pack);

        let layer_bind_group_layout = create_layer_bind_group_layout(&device);
        let layer_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layer pipeline layout"),
            bind_group_layouts: &[Some(&layer_bind_group_layout)],
            immediate_size: 0,
        });

        let mut pipeline_cache = HashMap::new();
        let builtin_pipeline = build_effect_pipeline(
            &device,
            &layer_pipeline_layout,
            "builtin",
            &EffectSource::new(BUILTIN_BODY_WGSL),
        )
        .context("compiling built-in effect pipeline")?;
        pipeline_cache.insert(BUILTIN_PIPELINE_KEY.to_string(), builtin_pipeline);
        let soften_pipeline = create_soften_pipeline(&device, &layer_pipeline_layout);

        let (final_bind_group_layout, final_pipeline) =
            create_final_pipeline(&device, surface_config.format);

        let warp = create_warp_target(&device, surface_config.width, surface_config.height);
        let warp_dummy_view = create_warp_dummy(&device, &queue);

        let final_buffer = uniform_buffer(&device, "final pass uniform", bytemuck::bytes_of(&FinalPassUniforms::identity()));
        // `overlay.set`'s image; transparent until one arrives.
        let (overlay_texture, overlay_view) = create_photo_texture(&device, &queue, 1, 1, &[0, 0, 0, 0]);
        // The Wall correction's photo; black (inert) until `set_correction_photo`.
        let (correction_texture, correction_view) = create_photo_texture(&device, &queue, 1, 1, &[0, 0, 0, 255]);
        let final_bind_group = create_final_bind_group(
            &device,
            &final_bind_group_layout,
            "final pass bind group",
            &composite_view,
            &composite_sampler,
            &final_buffer,
            design_view.as_ref().unwrap_or(&composite_view),
            &warp.view,
            &overlay_view,
            &correction_view,
        );

        let (photo_texture, photo_view) = create_photo_texture(&device, &queue, 1, 1, &[0, 0, 0, 255]);
        let bakes = crate::prepare::Bakes::new(&device, &queue, timestamps_supported);

        Ok(Self {
            instance,
            adapter,
            output,
            surface_config,
            device,
            queue,
            guard,
            bc_supported,
            timestamps_supported,
            preview: None,
            photo_texture,
            photo_view,
            photo_wall_luma: crate::wall_model::DEFAULT_WALL_LUMA,
            wall_dials: Default::default(),
            wall_version: 0,
            wall_room_level: crate::wall_model::Calibration::default().room_level,
            photo_blend: None,
            photo_lit_amount: 0.0,
            composite_texture,
            composite_view,
            composite_sampler,
            composite_width,
            composite_height,
            design_texture,
            design_view,
            mask_atlas,
            mask_atlas_view,
            mask_sampler,
            image_sampler,
            dummy_image_view,
            dummy_slots_view,
            noise_view,
            mips,
            soften_pipeline,
            white_mask_view,
            region_union_view,
            bakes,
            surface,
            feed_targets: HashMap::new(),
            layer_bind_group_layout,
            layer_pipeline_layout,
            pipeline_cache,
            final_bind_group_layout,
            final_pipeline,
            final_buffer,
            final_bind_group,
            overlay_texture,
            overlay_view,
            correction_texture,
            correction_view,
            has_correction_photo: false,
            warp,
            warp_dummy_view,
        })
    }

    /// The feed `name`'s target, created on first reference: a saved scene boots
    /// before anything has cued, and its reader just reads transparent until then.
    /// Canvas-sized for the engine's whole life, so bind groups can hold on to it.
    pub fn feed_target(&mut self, name: &str) -> Arc<Mutex<crate::video::ImageSource>> {
        if let Some(target) = self.feed_targets.get(name) {
            return Arc::clone(target);
        }
        let target = Arc::new(Mutex::new(crate::video::ImageSource::stage_output(self)));
        self.feed_targets.insert(name.to_string(), Arc::clone(&target));
        target
    }

    /// Free feed targets nothing holds but this table (no feed writes them, no
    /// plan reads them): `Feeds::gc_targets` calls it once it let go of its own.
    pub fn gc_feed_targets(&mut self) {
        self.feed_targets.retain(|_, t| Arc::strong_count(t) > 1);
    }

    /// Keep the wall bundle in step with the pack's photos + depth map: inline in a
    /// plain context, on a worker once `Core` turned `surface.async_loads` on.
    pub fn ensure_surface_bundle(&mut self, pack: &LoadedPack) {
        self.surface.ensure_bundle(&self.device, &self.queue, pack);
    }

    /// Keep the conditioning maps in step with `<show>/conditioning/maps.json`.
    pub fn ensure_conditioning(&mut self, show_dir: &std::path::Path, pack: &LoadedPack) {
        self.surface.ensure_conditioning(&self.device, &self.queue, show_dir, pack);
    }

    /// Region distance for these shapes (sorted region slices).
    pub fn request_region_sdf(&mut self, pack: &LoadedPack, shapes: impl IntoIterator<Item = Vec<u32>>) {
        self.surface.request_sdf(&self.device, &self.queue, pack, shapes);
    }

    /// Between frames: land surface work. True = re-point the plans' bind groups.
    pub fn poll_surface(&mut self) -> bool {
        self.surface.poll(&self.device, &self.queue)
    }

    /// Block until every surface load has landed (offscreen stills).
    pub fn finish_surface(&mut self) -> bool {
        self.surface.finish(&self.device, &self.queue)
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        match &mut self.output {
            Output::Window(surface) => surface.configure(&self.device, &self.surface_config),
            Output::Offscreen(o) => o.resize(&self.device, &self.surface_config),
        }
        // §5.14 — the LUT is one texel per output pixel, so it follows the
        // swapchain. Recreating it invalidates the final bind group.
        self.resize_warp(width, height);
    }

    /// Reallocate the warp LUT to `width × height` and rebuild the final-pass
    /// bind group around it. Cheap no-op when the size is unchanged.
    fn resize_warp(&mut self, width: u32, height: u32) {
        if self.warp.width == width && self.warp.height == height {
            return;
        }
        self.warp = create_warp_target(&self.device, width, height);
        self.rebuild_output_bind_groups();
    }

    /// The two bind groups that read the real LUT and the overlay: the
    /// projector's and the preview's program view.
    fn rebuild_output_bind_groups(&mut self) {
        self.final_bind_group = create_final_bind_group(
            &self.device,
            &self.final_bind_group_layout,
            "final pass bind group",
            &self.composite_view,
            &self.composite_sampler,
            &self.final_buffer,
            self.design_view.as_ref().unwrap_or(&self.composite_view),
            &self.warp.view,
            &self.overlay_view,
            &self.correction_view,
        );
        if let Some(pv) = self.preview.as_ref() {
            let group = self.program_bind_group(&pv.buffer);
            self.preview.as_mut().expect("checked").bind_group_program = group;
        }
    }

    /// The Wall correction's photo (`wall_model::correction_photo`, sRGB RGBA8): every
    /// bind group of the final pass reads it, the projector's and the preview's.
    pub fn set_correction_photo(&mut self, rgba: &[u8], width: u32, height: u32) {
        (self.correction_texture, self.correction_view) =
            create_photo_texture(&self.device, &self.queue, width, height, rgba);
        self.has_correction_photo = true;
        self.rebuild_output_bind_groups();
        self.rebuild_preview_leg_groups();
    }

    /// What `FinalPassUniforms::with_wall_correction` needs of the wall: (luminance,
    /// albedo_max, reflectance_contrast); None until a correction photo is set.
    pub fn wall_correction_inputs(&self) -> Option<[f32; 3]> {
        let levels = self.wall_dials.levels;
        self.has_correction_photo.then(|| [self.wall_luma(), levels[1], levels[2]])
    }

    /// Swap the `overlay.set` image (tightly packed RGBA8, sRGB-encoded). The
    /// leg previews keep the transparent one they were built with: their
    /// uniforms never ask for an overlay.
    pub fn set_overlay_image(&mut self, rgba: &[u8], width: u32, height: u32) {
        (self.overlay_texture, self.overlay_view) =
            create_photo_texture(&self.device, &self.queue, width, height, rgba);
        self.rebuild_output_bind_groups();
    }

    /// The show's calibration, for every view that draws the wall model.
    pub fn set_wall_calibration(&mut self, calibration: &crate::wall_model::Calibration) {
        // `surface_albedo` reads the dials live, so a bake that read them is stale (P3).
        if calibration.dials() != self.wall_dials {
            self.wall_version += 1;
        }
        self.wall_dials = calibration.dials();
        self.wall_room_level = calibration.room_level;
    }

    pub fn wall_dials(&self) -> crate::wall_model::WallDials {
        self.wall_dials
    }

    /// shader-memory P3: what a bake read of the wall, as one number that moves with
    /// the bundle bake, the conditioning set and the wall dials. Part of every
    /// [`crate::prepare::BakeKey`]: a plan whose bakes were keyed on an older one
    /// re-bakes (keeping the old result drawing until the new one lands).
    pub fn bake_surface_version(&self) -> u64 {
        self.surface.version() + self.wall_version
    }

    pub fn warp_size(&self) -> (u32, u32) {
        (self.warp.width, self.warp.height)
    }

    /// Perf-monitor PM1 — for `Instance::generate_report` (live resource
    /// counts per type, the leak signal).
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    pub fn backend(&self) -> wgpu::Backend {
        self.adapter.get_info().backend
    }

    /// Perf-monitor PM1 — bytes of the long-lived textures/buffers this
    /// context owns, sized from their descriptors. Swapchains are estimated
    /// (format × size × frame latency + 1 images, Metal's drawable count —
    /// the driver owns those allocations).
    pub fn owned_bytes(&self) -> u64 {
        use crate::perf::texture_bytes;
        let swapchain = |c: &wgpu::SurfaceConfiguration| {
            let block = c.format.block_copy_size(None).unwrap_or(4) as u64;
            c.width as u64 * c.height as u64 * block * (c.desired_maximum_frame_latency as u64 + 1)
        };
        let mut total = texture_bytes(&self.composite_texture)
            + self.design_texture.as_ref().map_or(0, texture_bytes)
            + texture_bytes(&self.mask_atlas)
            + texture_bytes(&self.warp.texture)
            + self.warp.buffer.size()
            + self.final_buffer.size()
            + texture_bytes(&self.photo_texture)
            + texture_bytes(&self.overlay_texture)
            + self.photo_blend.as_ref().map_or(0, |b| texture_bytes(&b.lit) + texture_bytes(&b.target))
            + self.surface.gpu_bytes()
            + self.bakes.gpu_bytes()
            + self.feed_targets.values().map(|t| t.lock().map_or(0, |t| t.gpu_bytes())).sum::<u64>()
            + match &self.output {
                Output::Window(_) => swapchain(&self.surface_config),
                Output::Offscreen(o) => texture_bytes(&o.texture),
            };
        if let Some(p) = self.preview.as_ref() {
            total += match &p.out {
                PreviewOut::Surface(_) => swapchain(&p.config),
                PreviewOut::Offscreen { texture, .. } => texture_bytes(texture),
            } + p.buffer.size()
                + p.extra_buffer.size()
                + p.file_buffer.size();
        }
        total
    }

    /// The frame the final pass draws into: the swapchain's next image, or
    /// the offscreen output. Offscreen, this is where backpressure lives
    /// (charged to `acquire` like a vsync wait): at most two submits stay
    /// in flight (a swapchain's frame latency), a GPU-`timed` frame first
    /// waits for the queue to drain (see `OffscreenOutput::wait_turn`), and
    /// `--paced` waits for the next virtual vsync. `timed` is ignored on a
    /// window.
    pub fn acquire_output(&self, timed: bool) -> Result<OutputFrame, AcquireError> {
        match &self.output {
            Output::Window(surface) => {
                let frame = acquired(surface.get_current_texture())?;
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                Ok(OutputFrame::Swapchain { frame, view })
            }
            Output::Offscreen(o) => {
                o.wait_turn(&self.device, timed);
                Ok(OutputFrame::Offscreen { view: Arc::clone(&o.view) })
            }
        }
    }

    /// Window path, a GPU-`timed` frame only: block until every earlier
    /// submit has finished, right before this frame's main submit, so the
    /// sampled frame runs **alone** on the GPU — the swapchain twin of
    /// `OffscreenOutput::wait_turn`'s drain (which already ran offscreen).
    /// Without it a timed frame's first pass begins while the previous
    /// frame's tail still draws and its span counts that wait (perf-monitor
    /// "windowed GPU timing over-reads"). Called after encoding, so the
    /// wait only covers whatever GPU work is still left; untimed frames
    /// (29 in 30 by default) never block here. Returns whether it waited.
    pub fn drain_before_timed_submit(&self, timed: bool) -> bool {
        if timed && matches!(self.output, Output::Window(_)) {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            true
        } else {
            false
        }
    }

    /// Present a frame from [`GpuContext::acquire_output`]; `submitted` is
    /// the submit that drew it (offscreen tracks it for the in-flight cap).
    pub fn present(&self, frame: OutputFrame, submitted: wgpu::SubmissionIndex) {
        match (frame, &self.output) {
            (OutputFrame::Swapchain { frame, .. }, _) => self.queue.present(frame),
            (OutputFrame::Offscreen { .. }, Output::Offscreen(o)) => {
                o.in_flight.borrow_mut().push_back(submitted);
            }
            (OutputFrame::Offscreen { .. }, Output::Window(_)) => {}
        }
    }

    /// Adapter name + backend for the bench report's machine info.
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    /// True while the LUT holds undefined contents (freshly allocated or just
    /// resized) and must be rebaked before the final pass reads it.
    pub fn warp_needs_bake(&self) -> bool {
        self.warp.needs_bake.get()
    }

    /// A frame the GPU rejected may have carried the LUT bake: bake again.
    pub fn redo_warp_bake(&self) {
        self.warp.needs_bake.set(true);
    }

    pub fn write_warp_uniforms(&self, uniforms: &WarpBakeUniforms) {
        self.queue
            .write_buffer(&self.warp.buffer, 0, bytemuck::bytes_of(uniforms));
    }

    /// Encode the LUT refill as step 0 of the frame — same encoder, same
    /// submit. Edit-triggered, never per frame: if this ever starts running
    /// every frame the design has gone wrong (§6).
    pub fn encode_warp_bake(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        {
            let mut pass = clear_pass(encoder, "warp bake pass", &self.warp.view, wgpu::Color::TRANSPARENT, timestamp_writes);
            pass.set_pipeline(&self.warp.pipeline);
            pass.set_bind_group(0, &self.warp.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.warp.needs_bake.set(false);
    }

    /// Copy a 4-byte-per-pixel texture into a new `MAP_READ` buffer with
    /// 256-aligned rows. Returns the buffer and its row pitch.
    pub fn encode_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> (wgpu::Buffer, u32) {
        self.encode_readback_reusing(encoder, texture, width, height, None)
    }

    /// [`Self::encode_readback`] into `reuse` (an unmapped readback buffer
    /// from an earlier call) when its size fits exactly; a new buffer
    /// otherwise.
    pub fn encode_readback_reusing(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        reuse: Option<wgpu::Buffer>,
    ) -> (wgpu::Buffer, u32) {
        let bytes_per_row = (width * 4).div_ceil(256) * 256;
        let size = (bytes_per_row * height) as u64;
        let buffer = reuse.filter(|b| b.size() == size).unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("preview readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        (buffer, bytes_per_row)
    }

    /// The offscreen final-pass target as it stands, row by row.
    #[cfg(test)]
    pub(crate) fn read_offscreen_output(&self) -> Vec<u8> {
        let Output::Offscreen(o) = &self.output else { panic!("offscreen only") };
        let (w, h) = (o.texture.width(), o.texture.height());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let (buffer, row) = self.encode_readback(&mut encoder, &o.texture, w, h);
        self.queue.submit(std::iter::once(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().expect("map callback").expect("map succeeded");
        let data = buffer.slice(..).get_mapped_range().expect("buffer is mapped");
        (0..h as usize).flat_map(|y| data[y * row as usize..][..w as usize * 4].to_vec()).collect()
    }

    /// Refresh the final-pass uniform: §5.4 output masters, the §5.6 promote
    /// mix, the §5.14 warp enable and background. `Core` calls it only when
    /// the bytes changed (each `write_buffer` is a staging allocation).
    pub fn write_final_pass(&self, uniforms: &FinalPassUniforms) {
        self.queue
            .write_buffer(&self.final_buffer, 0, bytemuck::bytes_of(uniforms));
    }

    /// The LED link's colour tap, first step (`led_out.rs`): `fs_led` over the
    /// final pass's own bind group, into an `Rgba16Float` target.
    pub fn create_led_pipeline(&self) -> wgpu::RenderPipeline {
        output_pipeline(
            &self.device,
            "led tap",
            final_pass_shader(),
            &[Some(&self.final_bind_group_layout)],
            "fs_led",
            wgpu::TextureFormat::Rgba16Float,
        )
    }

    /// Encode the final pass (live composite × design composite lerped by the
    /// promote mix → masters → alignment warp) onto `target_view`. Pulled out
    /// of `PassPlan` so the §5.6 frame orchestration in `Core` owns pass
    /// ordering: warp bake (when dirty), live composite, design composite (on
    /// demand), then this.
    pub fn encode_final(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = clear_pass(encoder, "final pass", target_view, wgpu::Color::BLACK, timestamp_writes);
        pass.set_pipeline(&self.final_pipeline);
        pass.set_bind_group(0, &self.final_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Compile (or recompile) a user-authored effect pipeline. Caller is
    /// responsible for keeping the cache key stable across hot-reloads.
    ///
    /// Validates the WGSL with `naga` first so a bad shader surfaces as an
    /// error rather than crashing the device (§3.6 swap-on-success).
    pub fn upsert_user_pipeline(&mut self, pipeline_key: &str, wgsl: &EffectSource) -> Result<()> {
        let pipeline = self.compile_user_pipeline(pipeline_key, wgsl)?;
        self.pipeline_cache
            .insert(pipeline_key.to_string(), pipeline);
        Ok(())
    }

    /// Compile without touching the cache. `pipeline_key` is only the label.
    /// **Holds wgpu's device-wide Metal lock for the whole compile**: call it
    /// on a shader the background compiler already prepared (`warm.rs`), or
    /// the render thread stalls.
    ///
    /// Under a validation scope: a shader that parses but the device refuses
    /// is an `Err` here, never an invalid pipeline in the cache (§2.14).
    pub fn compile_user_pipeline(&self, pipeline_key: &str, wgsl: &EffectSource) -> Result<EffectPipeline> {
        let (built, error) = crate::gpu_guard::scope(&self.device, || {
            build_effect_pipeline(&self.device, &self.layer_pipeline_layout, pipeline_key, wgsl)
        });
        match error {
            Some(e) => Err(anyhow::anyhow!("the GPU rejected the shader: {}", self.guard.scoped("pipeline compile", e))),
            None => built,
        }
    }
}

// ---------- wgpu boilerplate shared by every pass in this file ----------

/// A fragment-stage texture binding.
pub(crate) fn texture_entry(
    binding: u32,
    view_dimension: wgpu::TextureViewDimension,
    filterable: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

/// A fragment-stage filtering sampler binding.
pub(crate) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// A fragment-stage uniform buffer binding.
pub(crate) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A uniform buffer holding `contents`, rewritable with `write_buffer`.
pub(crate) fn uniform_buffer(device: &wgpu::Device, label: &str, contents: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

/// A fullscreen-triangle pipeline (no vertex buffers, one colour target): the
/// shape of every pass the engine draws.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment),
            targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// [`fullscreen_pipeline`] for a WGSL output shader over one or more bind
/// group layouts: `vs_main` + `fragment`, no blending.
pub(crate) fn output_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: String,
    bind_group_layouts: &[Option<&wgpu::BindGroupLayout>],
    fragment: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&format!("{label} shader")),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label} pipeline layout")),
        bind_group_layouts,
        immediate_size: 0,
    });
    fullscreen_pipeline(device, &format!("{label} pipeline"), &layout, &shader, "vs_main", fragment, format, None)
}

/// A render pass over one colour target, cleared to `clear` first.
pub(crate) fn clear_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    clear: wgpu::Color,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        multiview_mask: None,
        timestamp_writes,
    })
}

/// A swapchain-shaped configuration (also what an offscreen target keeps).
fn output_config(
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    alpha_mode: wgpu::CompositeAlphaMode,
) -> wgpu::SurfaceConfiguration {
    wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: width.max(1),
        height: height.max(1),
        present_mode: wgpu::PresentMode::AutoVsync,
        alpha_mode,
        view_formats: vec![],
        color_space: wgpu::SurfaceColorSpace::Auto,
        desired_maximum_frame_latency: 2,
    }
}

/// A window surface's configuration: its first sRGB format, its first alpha
/// mode, `frame_latency` images queued ahead of the screen
/// ([`PROJECTOR_FRAME_LATENCY`] / [`PREVIEW_FRAME_LATENCY`]).
fn window_config(
    surface: &wgpu::Surface<'_>,
    adapter: &wgpu::Adapter,
    width: u32,
    height: u32,
    frame_latency: u32,
) -> wgpu::SurfaceConfiguration {
    let caps = surface.get_capabilities(adapter);
    let format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
    let mut config = output_config(format, width, height, caps.alpha_modes[0]);
    config.desired_maximum_frame_latency = frame_latency;
    config
}

/// A linear, clamp-to-edge sampler.
fn linear_clamp_sampler(device: &wgpu::Device, label: &str) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

pub(crate) fn create_layer_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    use wgpu::TextureViewDimension::{D2Array, D2};
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("layer bind group layout"),
        entries: &[
            // 0: mask atlas (Texture2DArray<R8>), 1: its sampler
            texture_entry(0, D2Array, true),
            sampler_entry(1),
            // 2: FrameState (shared), 3: LayerParams (per pass)
            uniform_entry(2),
            uniform_entry(3),
            // 4: C5 image input (HAP frame / still; 1×1 dummy when unbound), 5: its sampler
            texture_entry(4, D2, true),
            sampler_entry(5),
            // 6: a clip fade's outgoing image (1×1 dummy when none is fading)
            texture_entry(6, D2, true),
            // 7: the image's seamless-loop start (`ClipWindow::seam`; the 1×1 dummy without one),
            // 16: the same for 6
            texture_entry(7, D2, true),
            texture_entry(16, D2, true),
            // 8: the layer's memory (shader-memory K2; the 1×1 dummy without one)
            texture_entry(8, D2, true),
            // 9: the layer's bake, `fn prepare` (shader-memory P1; the 1×1 dummy without one)
            texture_entry(9, D2, true),
            // 10: the layer's slots, `fn tick` (K12): `Rgba32Float`, `textureLoad` only,
            // so unfilterable (core: no `float32-filterable` feature needed)
            texture_entry(10, D2, false),
            // 11: the wall bundle (surface reads, S1), 12: the conditioning maps (S2),
            // 13: region distance (S4)
            texture_entry(11, D2Array, true),
            texture_entry(12, D2Array, true),
            texture_entry(13, D2Array, true),
            // 14: the layer's soft image (`sample_image_blur`; the 1×1 dummy without one),
            // 15: the blue-noise tile (`blue_noise`, shared)
            texture_entry(14, D2, true),
            texture_entry(15, D2, true),
        ],
    })
}

/// A pass's per-layer state textures (shader-memory): binding 8 its memory, 9 its
/// bake, 10 its slots, 14 its soft image; and its images' seamless-loop starts,
/// 7 (the image's) and 16 (a clip fade's outgoing one). `None` binds the
/// matching 1×1 dummy.
#[derive(Clone, Copy, Default)]
pub struct PassTextures<'a> {
    pub feedback: Option<&'a wgpu::TextureView>,
    pub prepared: Option<&'a wgpu::TextureView>,
    pub slots: Option<&'a wgpu::TextureView>,
    pub soft: Option<&'a wgpu::TextureView>,
    pub image_seam: Option<&'a wgpu::TextureView>,
    pub image_from_seam: Option<&'a wgpu::TextureView>,
}

/// The layer bind group: shared mask atlas + frame state, the pass's own
/// uniform, and its image (or the dummy). The one constructor every pass
/// and probe item goes through, so the slot layout lives in one place.
/// The two uniforms are buffer *ranges*: a plan packs its FrameState and
/// every pass's LayerParams into one buffer at aligned offsets.
pub fn layer_bind_group(
    gpu: &GpuContext,
    label: &str,
    frame_state: wgpu::BufferBinding<'_>,
    layer_params: wgpu::BufferBinding<'_>,
    image: Option<&wgpu::TextureView>,
    image_from: Option<&wgpu::TextureView>,
    state: PassTextures<'_>,
) -> wgpu::BindGroup {
    bind_group_over(gpu, &gpu.mask_atlas_view, label, frame_state, layer_params, image, image_from, state)
}

/// [`layer_bind_group`] for a chain stage or a `canvas` layer: the mask is white
/// everywhere, at slice 0.
pub fn white_mask_bind_group(
    gpu: &GpuContext,
    label: &str,
    frame_state: wgpu::BufferBinding<'_>,
    layer_params: wgpu::BufferBinding<'_>,
    image: Option<&wgpu::TextureView>,
    image_from: Option<&wgpu::TextureView>,
    state: PassTextures<'_>,
) -> wgpu::BindGroup {
    bind_group_over(gpu, &gpu.white_mask_view, label, frame_state, layer_params, image, image_from, state)
}

/// [`layer_bind_group`] for a master effect: the union of every region as its mask
/// (slice 0), or the white one when `spill` (a `canvas` layer lights the whole frame).
pub fn post_bind_group(
    gpu: &GpuContext,
    label: &str,
    frame_state: wgpu::BufferBinding<'_>,
    layer_params: wgpu::BufferBinding<'_>,
    image: Option<&wgpu::TextureView>,
    state: PassTextures<'_>,
    spill: bool,
) -> wgpu::BindGroup {
    let mask = if spill { &gpu.white_mask_view } else { &gpu.region_union_view };
    bind_group_over(gpu, mask, label, frame_state, layer_params, image, None, state)
}

#[allow(clippy::too_many_arguments)]
fn bind_group_over(
    gpu: &GpuContext,
    mask: &wgpu::TextureView,
    label: &str,
    frame_state: wgpu::BufferBinding<'_>,
    layer_params: wgpu::BufferBinding<'_>,
    image: Option<&wgpu::TextureView>,
    image_from: Option<&wgpu::TextureView>,
    state: PassTextures<'_>,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &gpu.layer_bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(mask),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&gpu.mask_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(frame_state),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Buffer(layer_params),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(
                    image.unwrap_or(&gpu.dummy_image_view),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&gpu.image_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(
                    image_from.unwrap_or(&gpu.dummy_image_view),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(state.image_seam.unwrap_or(&gpu.dummy_image_view)),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: wgpu::BindingResource::TextureView(state.image_from_seam.unwrap_or(&gpu.dummy_image_view)),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(state.feedback.unwrap_or(&gpu.dummy_image_view)),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(state.prepared.unwrap_or(&gpu.dummy_image_view)),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(state.slots.unwrap_or(&gpu.dummy_slots_view)),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(gpu.surface.bundle_view()),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(gpu.surface.conditioning_view()),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: wgpu::BindingResource::TextureView(gpu.surface.sdf_view()),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(state.soft.unwrap_or(&gpu.dummy_image_view)),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: wgpu::BindingResource::TextureView(&gpu.noise_view),
            },
        ],
    })
}

fn create_white_mask(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("chain stage mask (1×1 white)"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &[255],
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// The union of the pack's raw region masks as a one-slice array (summed, not
/// maxed: two antialiased edges meeting at a seam are together solid). Edge fades
/// stay the regions' own: the union only stops light leaving the surface.
fn create_region_union(device: &wgpu::Device, queue: &wgpu::Queue, pack: &LoadedPack) -> wgpu::TextureView {
    let (w, h) = (pack.atlas_width, pack.atlas_height);
    let slice = (w * h) as usize;
    let mut union = vec![0u8; slice];
    for mask in pack.mask_atlas.chunks_exact(slice).take(pack.region_count as usize) {
        for (u, &v) in union.iter_mut().zip(mask) {
            *u = u.saturating_add(v);
        }
    }
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("region union mask (master effects)"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &union,
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// The blue-noise tile, as shipped.
fn create_blue_noise(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("blue noise tile"),
            size: wgpu::Extent3d { width: BLUE_NOISE_SIZE, height: BLUE_NOISE_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        BLUE_NOISE,
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

/// The soft image's writer: the prelude's `sample_image` behind `fs_soften`, into a
/// soft image's level 0, replacing what was there.
fn create_soften_pipeline(device: &wgpu::Device, layout: &wgpu::PipelineLayout) -> wgpu::RenderPipeline {
    let stub = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(0.0); }";
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("soften shader"),
        source: wgpu::ShaderSource::Wgsl(format!("{}\n{SOFTEN_WGSL}", compose_shader(stub)).into()),
    });
    fullscreen_pipeline(device, "soften pipeline", layout, &shader, "vs_main", "fs_soften", COMPOSITE_FORMAT, None)
}

/// Binding 10's stand-in: wgpu zero-initialises it, so `slot(i)` reads 0.
fn create_dummy_slots(device: &wgpu::Device) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("slots dummy (1×1 Rgba32Float zero)"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_dummy_image(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("image input dummy (1×1 transparent)"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &[0, 0, 0, 0],
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_composite(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("composite buffer"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COMPOSITE_FORMAT,
        // COPY_SRC: probe thumbnails and `effect.thumbnail` read it back.
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view, linear_clamp_sampler(device, "composite sampler"))
}

fn upload_mask_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pack: &LoadedPack,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mask atlas (Texture2DArray<R8>)"),
        size: wgpu::Extent3d {
            width: pack.atlas_width,
            height: pack.atlas_height,
            depth_or_array_layers: pack.atlas_layers(),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pack.mask_atlas,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(pack.atlas_width),
            rows_per_image: Some(pack.atlas_height),
        },
        wgpu::Extent3d {
            width: pack.atlas_width,
            height: pack.atlas_height,
            depth_or_array_layers: pack.atlas_layers(),
        },
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (texture, view, linear_clamp_sampler(device, "mask atlas sampler"))
}

/// Put a finished edge-fade bake into the atlas and the pack. Returns whether the
/// atlas grew: plans then call [`crate::compositor::PassPlan::feather_landed`]
/// either way, to draw from the new slices.
pub fn land_feather(gpu: &mut GpuContext, pack: &mut LoadedPack, baked: crate::feather::Baked) -> bool {
    let grew = grow_mask_atlas(gpu, baked.layout.layers);
    for (slice, bytes) in &baked.slices {
        write_mask_slice(gpu, *slice, bytes);
    }
    pack.feather_commit(baked.layout, baked.applied);
    grew
}

/// Grow the mask atlas to `layers` slices, keeping what it holds. The old view
/// lives on in any bind group still pointing at it until the plans re-point.
/// It never shrinks.
fn grow_mask_atlas(gpu: &mut GpuContext, layers: u32) -> bool {
    let old = gpu.mask_atlas.size();
    if layers <= old.depth_or_array_layers {
        return false;
    }
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mask atlas (Texture2DArray<R8>)"),
        size: wgpu::Extent3d { depth_or_array_layers: layers, ..old },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: gpu.mask_atlas.usage(),
        view_formats: &[],
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mask atlas grow"),
    });
    encoder.copy_texture_to_texture(gpu.mask_atlas.as_image_copy(), texture.as_image_copy(), old);
    gpu.queue.submit([encoder.finish()]);
    gpu.mask_atlas_view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    gpu.mask_atlas = texture;
    true
}

/// Replace one mask atlas slice.
fn write_mask_slice(gpu: &GpuContext, slice: u32, bytes: &[u8]) {
    let size = gpu.mask_atlas.size();
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &gpu.mask_atlas,
            mip_level: 0,
            origin: wgpu::Origin3d { x: 0, y: 0, z: slice },
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width),
            rows_per_image: Some(size.height),
        },
        wgpu::Extent3d { width: size.width, height: size.height, depth_or_array_layers: 1 },
    );
}

/// The memory texture format (K5): filterable, linear, any meaning.
pub const MEMORY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// A bake's format (shader-memory P1): filterable, mipped, any meaning.
pub const PREPARED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The slots' format (K12): exact, so counters accumulate without drift. Core
/// WebGPU renders to it and `textureLoad`s it (no filtering, no blending).
pub const SLOTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// Slots per layer (K12): the slots texture is `SLOT_COUNT`×1.
pub const SLOT_COUNT: u32 = 64;

#[cfg(test)]
mod tests;

fn create_final_pipeline(
    device: &wgpu::Device,
    swapchain_format: wgpu::TextureFormat,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    use wgpu::TextureViewDimension::D2;
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("final pass bind group layout"),
        entries: &[
            texture_entry(0, D2, true),
            sampler_entry(1),
            uniform_entry(2),
            // §5.6 — the design-leg composite (or the live view again in
            // single-leg mode / preview blits, where mix is 0).
            texture_entry(3, D2, true),
            // §5.14 — the baked offset LUT. Non-filterable on purpose: it is
            // only ever `textureLoad`ed, which is what keeps a 32-bit float
            // format on core wgpu.
            texture_entry(4, D2, false),
            // `overlay.set`'s image.
            texture_entry(5, D2, true),
            // The Wall correction's blurred reflectance (`correction_photo`).
            texture_entry(6, D2, true),
        ],
    });
    let pipeline = output_pipeline(device, "final pass", final_pass_shader(), &[Some(&bgl)], "fs_main", swapchain_format);
    (bgl, pipeline)
}

#[allow(clippy::too_many_arguments)]
fn create_final_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    live_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    uniforms: &wgpu::Buffer,
    design_view: &wgpu::TextureView,
    warp_view: &wgpu::TextureView,
    overlay_view: &wgpu::TextureView,
    wall_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(live_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(design_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(warp_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(overlay_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(wall_view),
            },
        ],
    })
}

/// The surface photo as `Rgba8UnormSrgb` (sampling linearizes it).
/// `rgba` is tightly packed, `width × height × 4` bytes.
fn create_photo_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> (wgpu::Texture, wgpu::TextureView) {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("surface photo"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// §5.14 — allocate the offset LUT at the output's exact size, plus its bake
/// pipeline and uniform buffer. Contents are undefined until the first bake,
/// which is why `needs_bake` starts true.
fn create_warp_target(device: &wgpu::Device, width: u32, height: u32) -> WarpTarget {
    let width = width.max(1);
    let height = height.max(1);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("warp offset LUT"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: WARP_LUT_FORMAT,
        // COPY_SRC so the baked field can be read back — used by the
        // bake-matches-the-CPU-model test, and the obvious debug hook if a
        // camera-driven field ever needs inspecting.
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("warp bake bind group layout"),
        entries: &[uniform_entry(0)],
    });
    let buffer = uniform_buffer(device, "warp bake uniform", bytemuck::bytes_of(&WarpBakeUniforms::zeroed()));
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("warp bake bind group"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });

    let pipeline = output_pipeline(
        device,
        "warp bake",
        compose_output_shader(WARP_BAKE_WGSL),
        &[Some(&bgl)],
        "fs_main",
        WARP_LUT_FORMAT,
    );

    WarpTarget {
        texture,
        view,
        pipeline,
        bind_group,
        buffer,
        width,
        height,
        needs_bake: std::cell::Cell::new(true),
    }
}

/// The 1×1 zero LUT bound wherever the warp must be off (§3.4).
fn create_warp_dummy(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("warp LUT dummy (1x1 zero)"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: WARP_LUT_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[0u8; 8],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}
