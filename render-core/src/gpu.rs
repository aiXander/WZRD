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
//! The compositor in `compositor.rs` owns the pass plan and ticks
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
/// A bake's mip chain (`prepare.rs`).
pub(crate) const PREPARE_MIPS_WGSL: &str = include_str!("shaders/prepare_mips.wgsl");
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
    /// wall bundle loaded, spare) — `conditioning_bound` / `surface_dark_bound`.
    pub surface_flags: [u32; 4],
    /// (wall_luma, albedo_max, reflectance_contrast, spare) for `surface_albedo`.
    pub wall: [f32; 4],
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
            wall: [0.18, 2.5, 1.0, 0.0],
        }
    }

    /// The surface reads' fields, from what the GPU context holds now.
    pub fn with_surface(mut self, gpu: &GpuContext) -> Self {
        let f = gpu.surface.flags();
        let dials = gpu.wall_dials();
        self.depth_bound = if f.bundle.depth { 1.0 } else { 0.0 };
        self.surface_flags = [f.conditioning_bits, f.bundle.dark as u32, f.bundle.loaded as u32, 0];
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
    /// The `@wall` override (0..1, shader-memory W1): `fs_main` scales the output by
    /// `mix(1, wall_weight(uv), wall)`, skipping the taps at 0.
    pub wall: f32,
    /// WGSL aligns the next field (an array of vec4) to 16 bytes.
    pub _pad_wall: [f32; 3],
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
fn bound_image_meta(image_box: [f32; 4], encoding: ImageEncoding) -> [f32; 4] {
    let [x0, y0, x1, y1] = image_box;
    [
        1.0,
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
            wall: 0.0,
            _pad_wall: [0.0; 3],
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
    pub fn with_image(mut self, image_box: [f32; 4], encoding: ImageEncoding) -> Self {
        self.image_box = image_box;
        self.image_meta = bound_image_meta(image_box, encoding);
        self
    }

    /// This pass is mid clip fade: `from` is the outgoing image's rect +
    /// encoding (`None` = fading in from nothing).
    pub fn with_fade(mut self, from: Option<([f32; 4], ImageEncoding)>, mix: f32, mode: u32) -> Self {
        self.image_from_meta = [0.0; 4];
        if let Some((image_box, encoding)) = from {
            self.image_from_box = image_box;
            self.image_from_meta = bound_image_meta(image_box, encoding);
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
    /// pass — the composites (and therefore the operator preview) stay
    /// un-mastered; only the projector output is scaled.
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
        }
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

/// What a preview blit samples (docs/TODO/native-preview-underlay.md D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewInput {
    /// One leg's composite, no warp (Perform's monitor, Prepare).
    Leg(Leg),
    /// The projector's own final pass — live × design promote mix, the real
    /// warp LUT (indexed by uv), test pattern (Align).
    Program,
}

/// `fs_preview`'s group-1 uniform: `weights` = (dim, photo_weight,
/// light_weight, _); `surface` = (amount 0..1, the wall's linear luminance
/// where light lands, enabled, the room photo's gain) + `dials` — the physical wall
/// model (`wall_model.wgsl`), which replaces the two weights when enabled.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PreviewExtraUniforms {
    pub weights: [f32; 4],
    pub surface: [f32; 4],
    pub dials: crate::wall_model::WallDials,
}

impl PreviewExtraUniforms {
    pub fn new(dim: f32, photo_weight: f32, light_weight: f32) -> Self {
        Self {
            weights: [dim, photo_weight, light_weight, 0.0],
            surface: [0.0; 4],
            dials: Default::default(),
        }
    }

    /// Switch to the physical model at `amount` (0 = pure light), with the
    /// wall's luminance as its reflectance reference.
    pub fn with_surface(mut self, amount: Option<f32>, wall_luma: f32, room_gain: f32, dials: crate::wall_model::WallDials) -> Self {
        if let Some(a) = amount {
            self.surface = [a.clamp(0.0, 1.0), wall_luma.max(1e-3), 1.0, room_gain];
            self.dials = dials;
        }
        self
    }
}

/// The pack's bright crop (`surface_lit`) and the cached dark↔lit mix the
/// preview shows: the mix is baked into `target` only when the amount changes,
/// so at rest a mixed wall costs the same one texture read as a plain photo.
struct PhotoBlend {
    lit: wgpu::Texture,
    lit_view: wgpu::TextureView,
    /// The lit crop's luminance under the regions: the reflectance reference.
    lit_wall_luma: f32,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    uniform: wgpu::Buffer,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    /// The amount `target` holds; `None` until the first bake.
    baked: Option<f32>,
}

/// `fs_file`'s uniform (Studio file preview, P1): where the image lands in
/// dest uv (contain-fit) and how to read it — mirrors `FileUniforms` in
/// `file_preview.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FilePreviewUniforms {
    pub image_box: [f32; 4],
    /// (bound, encoding, 1 / box width, 1 / box height).
    pub image_meta: [f32; 4],
}

impl FilePreviewUniforms {
    /// Nothing open: the slot shows black.
    pub fn empty() -> Self {
        Self { image_box: [0.0; 4], image_meta: [0.0; 4] }
    }

    /// An `image` (w×h px) contain-fitted into a `target` (w×h px) drawable.
    pub fn contain(image: (u32, u32), target: (u32, u32), encoding: ImageEncoding) -> Self {
        let ia = image.0.max(1) as f32 / image.1.max(1) as f32;
        let ta = target.0.max(1) as f32 / target.1.max(1) as f32;
        let (bw, bh) = if ia > ta { (1.0, ta / ia) } else { (ia / ta, 1.0) };
        let (x0, y0) = ((1.0 - bw) * 0.5, (1.0 - bh) * 0.5);
        Self {
            image_box: [x0, y0, x0 + bw, y0 + bh],
            image_meta: [1.0, encoding.as_f32(), 1.0 / bw.max(1e-6), 1.0 / bh.max(1e-6)],
        }
    }
}

/// What a preview present draws: a leg / the program view through
/// `fs_preview`, or (Studio P1) the file preview's bind group through
/// `fs_file` (`None` = nothing open → black).
#[derive(Clone, Copy)]
pub enum PreviewDraw<'a> {
    View(PreviewInput),
    File(Option<&'a wgpu::BindGroup>),
}

/// Where the preview blit lands: the underlay's swapchain, or (§2.10 bench)
/// an offscreen texture so a windowless run pays the same blit + decode.
enum PreviewOut {
    Surface(wgpu::Surface<'static>),
    Offscreen {
        texture: wgpu::Texture,
        view: Arc<wgpu::TextureView>,
    },
}

/// One acquired preview image (see [`PreviewOut`]).
enum PreviewFrame {
    Surface {
        frame: wgpu::SurfaceTexture,
        view: wgpu::TextureView,
    },
    Offscreen(Arc<wgpu::TextureView>),
}

impl PreviewFrame {
    fn view(&self) -> &wgpu::TextureView {
        match self {
            PreviewFrame::Surface { view, .. } => view,
            PreviewFrame::Offscreen(v) => v,
        }
    }

    fn present(self, queue: &wgpu::Queue) {
        if let PreviewFrame::Surface { frame, .. } = self {
            queue.present(frame);
        }
    }
}

/// Native operator-preview swapchain: a second surface the same device
/// blits onto — the Resolume-style preview. Runs `fs_preview`, the
/// final-pass math plus a preview-only group 1 (surface photo + weights).
///
/// Bind groups: one per leg (dummy 1×1 LUT, warp off — the §5.6 source
/// toggle: LIVE renders with the real masters, DESIGN un-mastered) and one
/// for the program view (the real LUT, which `fs_preview` indexes by uv
/// because this target is never the LUT's size — D4).
pub struct PreviewTarget {
    out: PreviewOut,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    /// Studio file preview (P1): `fs_file` + its group 0 layout + uniform.
    file_pipeline: wgpu::RenderPipeline,
    file_layout: wgpu::BindGroupLayout,
    file_buffer: wgpu::Buffer,
    bind_group_live: wgpu::BindGroup,
    bind_group_design: wgpu::BindGroup,
    /// Rebuilt whenever the warp LUT is reallocated (`resize_warp`).
    bind_group_program: wgpu::BindGroup,
    /// `FinalPassUniforms`, rewritten per present from the caller's view.
    buffer: wgpu::Buffer,
    extra_layout: wgpu::BindGroupLayout,
    extra_buffer: wgpu::Buffer,
    /// Dark photo + reflectance + weights; rebuilt when a photo changes.
    extra_bind_group: wgpu::BindGroup,
    /// The same with the baked dark↔lit mix; drawn when `show_blend`.
    extra_bind_group_blend: Option<wgpu::BindGroup>,
    /// The lit amount is > 0 (at 0 the dark photo draws directly).
    show_blend: bool,
}

/// §5.14 — the baked offset LUT plus everything needed to refill it.
///
/// Sized exactly to the projector swapchain so the final pass can index it by
/// framebuffer pixel with `textureLoad` (exact, unfiltered, no sampler). A
/// resize recreates it and marks it dirty; the rebake is encoded into the same
/// frame encoder ahead of the final pass, so there is no window in which the
/// final pass could sample a LUT of the wrong size.
pub struct WarpTarget {
    /// Held to keep the wgpu resource alive; the view is what gets bound.
    #[allow(dead_code)]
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
    /// Whether the device was created with `TEXTURE_COMPRESSION_BC` (HAP
    /// clips need it; stills don't).
    pub bc_supported: bool,
    /// Whether the device was created with `TIMESTAMP_QUERY` (perf PM2 GPU
    /// columns) — only when asked for *and* offered.
    pub timestamps_supported: bool,

    /// Attached/detached by the host at runtime (None headless / pre-attach).
    pub preview: Option<PreviewTarget>,
    /// The pack's surface photo for the preview's PHOTO/BOTH backdrops —
    /// `overlay.set`'s image, bound by the final pass; 1×1 transparent until one
    /// arrives.
    overlay_texture: wgpu::Texture,
    overlay_view: wgpu::TextureView,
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
    /// Bound through the homography bind group; not sampled directly.
    #[allow(dead_code)]
    pub composite_sampler: wgpu::Sampler,
    pub composite_width: u32,
    pub composite_height: u32,

    /// §5.6 DESIGN-leg composite — the scratchpad target, rendered on demand
    /// only. `None` in single-leg (headless) mode, where memory stays what
    /// it was pre-two-deck.
    pub design_texture: Option<wgpu::Texture>,
    pub design_view: Option<wgpu::TextureView>,

    /// Held to keep the wgpu resource alive; not sampled directly.
    #[allow(dead_code)]
    pub mask_atlas: wgpu::Texture,
    pub mask_atlas_view: wgpu::TextureView,
    pub mask_sampler: wgpu::Sampler,

    /// C5 image input: the shared bilinear clamp sampler, and the 1×1
    /// transparent texture every pass without an image binds in slot 4.
    pub image_sampler: wgpu::Sampler,
    pub dummy_image_view: wgpu::TextureView,
    /// Binding 10 without slots: 1×1 `Rgba32Float` zero (`slot(i)` reads 0).
    pub dummy_slots_view: wgpu::TextureView,
    /// Every layer's `fn prepare` bake (shader-memory P1–P3): once per process, beside
    /// the surface bundle, shared by both legs, feeds and retiring plans.
    pub bakes: crate::prepare::Bakes,
    /// A 1×1 white one-slice "atlas": a chain stage reads it as its mask, so a
    /// generator paints its whole box and only the layer's last effect is cut to
    /// the region. No shader or uniform pays for this.
    white_mask_view: wgpu::TextureView,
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

        let (output, surface_config) = match surface {
            Some(surface) => {
                let surface_caps = surface.get_capabilities(&adapter);
                let surface_format = surface_caps
                    .formats
                    .iter()
                    .copied()
                    .find(|f| f.is_srgb())
                    .unwrap_or(surface_caps.formats[0]);
                let surface_config = wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format: surface_format,
                    width: width.max(1),
                    height: height.max(1),
                    present_mode: wgpu::PresentMode::AutoVsync,
                    alpha_mode: surface_caps.alpha_modes[0],
                    view_formats: vec![],
                    color_space: wgpu::SurfaceColorSpace::Auto,
                    desired_maximum_frame_latency: 2,
                };
                surface.configure(&device, &surface_config);
                (Output::Window(surface), surface_config)
            }
            None => {
                let config = wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format: OFFSCREEN_OUTPUT_FORMAT,
                    width: width.max(1),
                    height: height.max(1),
                    present_mode: wgpu::PresentMode::AutoVsync,
                    alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                    view_formats: vec![],
                    color_space: wgpu::SurfaceColorSpace::Auto,
                    desired_maximum_frame_latency: 2,
                };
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
        let white_mask_view = create_white_mask(&device, &queue);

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

        let (final_bind_group_layout, final_pipeline) =
            create_final_pipeline(&device, surface_config.format);

        let warp = create_warp_target(&device, surface_config.width, surface_config.height);
        let warp_dummy_view = create_warp_dummy(&device, &queue);

        let final_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("final pass uniform"),
            contents: bytemuck::bytes_of(&FinalPassUniforms::identity()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        // `overlay.set`'s image; transparent until one arrives.
        let (overlay_texture, overlay_view) = create_photo_texture(&device, &queue, 1, 1, &[0, 0, 0, 0]);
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
            bc_supported,
            timestamps_supported,
            preview: None,
            photo_texture,
            photo_view,
            photo_wall_luma: 0.18,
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
            white_mask_view,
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
        );
        if let Some(pv) = self.preview.as_mut() {
            pv.bind_group_program = create_final_bind_group(
                &self.device,
                &self.final_bind_group_layout,
                "preview bind group (program)",
                &self.composite_view,
                &self.composite_sampler,
                &pv.buffer,
                self.design_view.as_ref().unwrap_or(&self.composite_view),
                &self.warp.view,
                &self.overlay_view,
            );
        }
    }

    /// Swap the `overlay.set` image (tightly packed RGBA8, sRGB-encoded). The
    /// leg previews keep the transparent one they were built with: their
    /// uniforms never ask for an overlay.
    pub fn set_overlay_image(&mut self, rgba: &[u8], width: u32, height: u32) {
        (self.overlay_texture, self.overlay_view) =
            create_photo_texture(&self.device, &self.queue, width, height, rgba);
        self.rebuild_output_bind_groups();
    }

    /// Upload the pack's surface photo (tightly packed RGBA8, sRGB-encoded)
    /// for the preview's photo weight. Sampled as `Rgba8UnormSrgb`, so the
    /// shader sees linear light. Drops the dark↔lit mix, which reads this
    /// photo: upload the lit one after it.
    ///
    /// `coverage` is `LoadedPack::coverage`: the brightness that matters is the
    /// wall's where light can land, not a daylit sky's.
    pub fn set_surface_photo(&mut self, rgba: &[u8], width: u32, height: u32, coverage: &[u8]) {
        let (texture, view) = create_photo_texture(&self.device, &self.queue, width, height, rgba);
        self.photo_texture = texture;
        self.photo_view = view;
        self.photo_wall_luma = wall_luma(rgba, width, height, coverage);
        self.photo_blend = None;
        self.rebuild_preview_extra_groups();
    }

    /// Upload the pack's bright crop. Both photos stay on the GPU so moving
    /// the preview's dark↔lit slider costs no decode on the render thread.
    ///
    /// `reflectance` is the same photo with the show's region gains baked in: the
    /// wall's luminance is measured on `rgba`, since a gain corrects a material,
    /// not the exposure.
    pub fn set_surface_photo_lit(&mut self, rgba: &[u8], reflectance: &[u8], width: u32, height: u32, coverage: &[u8]) {
        let (lit, lit_view) = create_photo_texture(&self.device, &self.queue, width, height, reflectance);
        self.photo_blend = Some(create_photo_blend(
            &self.device,
            &self.photo_view,
            self.photo_texture.size(),
            lit,
            lit_view,
            wall_luma(rgba, width, height, coverage),
            &self.composite_sampler,
        ));
        self.rebuild_preview_extra_groups();
    }

    /// Point the preview's group 1 at the current photos: the room photo is the
    /// dark one or the baked mix, the reflectance always the lit crop if any.
    fn rebuild_preview_extra_groups(&mut self) {
        let Some(pv) = self.preview.as_mut() else { return };
        let reflectance = self.photo_blend.as_ref().map_or(&self.photo_view, |b| &b.lit_view);
        pv.extra_bind_group = create_preview_extra_bind_group(
            &self.device,
            &pv.extra_layout,
            &self.photo_view,
            reflectance,
            &pv.extra_buffer,
        );
        pv.extra_bind_group_blend = self.photo_blend.as_ref().map(|b| {
            create_preview_extra_bind_group(&self.device, &pv.extra_layout, &b.target_view, reflectance, &pv.extra_buffer)
        });
    }

    /// How far the preview's wall photo is from dark (0) to lit (1). Takes
    /// effect at the next preview present; a pack without a lit photo stays dark.
    pub fn set_preview_lit(&mut self, amount: f32) {
        self.photo_lit_amount = amount.clamp(0.0, 1.0);
        if let Some(pv) = self.preview.as_mut() {
            pv.show_blend = self.photo_lit_amount > 0.0;
        }
    }

    /// The shown wall's lit amount: 0 without a lit photo.
    fn shown_lit_amount(&self) -> f32 {
        self.photo_blend.as_ref().map_or(0.0, |_| self.photo_lit_amount)
    }

    /// The cached mix must be rebaked before the next preview draw. Amount 0
    /// draws the dark photo directly, so it never needs one.
    pub fn photo_blend_needs_bake(&self) -> bool {
        let amount = self.shown_lit_amount();
        amount > 0.0 && self.photo_blend.as_ref().is_some_and(|b| b.baked != Some(amount))
    }

    /// Refill the cached mix (its own submit, like the preview). Edit-triggered,
    /// never per frame: guard with `photo_blend_needs_bake`.
    pub fn bake_photo_blend(&mut self, timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>) {
        let amount = self.shown_lit_amount();
        if let Some(blend) = self.photo_blend.as_mut() {
            encode_photo_blend_bake(&self.device, &self.queue, blend, amount, timestamp_writes);
        }
    }

    /// The reflectance photo's luminance under the regions, so a typical lit
    /// patch of wall reflects the light 1:1.
    pub fn wall_luma(&self) -> f32 {
        self.photo_blend.as_ref().map_or(self.photo_wall_luma, |b| b.lit_wall_luma)
    }

    /// The gain on the shown room photo: the calibrated room level at dark ↔ lit 0,
    /// where the darkened surface should read as a dim room. It eases to 1 at the lit
    /// crop, geometrically like the bake.
    pub fn room_gain(&self) -> f32 {
        self.wall_room_level.powf(1.0 - self.shown_lit_amount())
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
    /// (format × size × 3 images — the driver owns those allocations).
    pub fn owned_bytes(&self) -> u64 {
        use crate::perf::texture_bytes;
        let swapchain = |c: &wgpu::SurfaceConfiguration| {
            let block = c.format.block_copy_size(None).unwrap_or(4) as u64;
            c.width as u64 * c.height as u64 * block * 3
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

    /// True when there is no window surface (PM3 bench).
    pub fn is_offscreen(&self) -> bool {
        matches!(self.output, Output::Offscreen(_))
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
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("warp bake pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.warp.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes,
            });
            pass.set_pipeline(&self.warp.pipeline);
            pass.set_bind_group(0, &self.warp.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.warp.needs_bake.set(false);
    }

    /// Attach the native preview surface (app-collapse Step 3). Idempotent
    /// per target: a second call replaces the previous preview wholesale.
    pub fn attach_preview(
        &mut self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let surface = self
            .instance
            .create_surface(target)
            .context("creating preview surface")?;
        let caps = surface.get_capabilities(&self.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&self.device, &config);
        self.install_preview(PreviewOut::Surface(surface), config);
        log::info!("preview surface attached ({width}x{height}, {format:?})");
        Ok(())
    }

    /// §2.10 bench: a preview target with no surface — the blit lands in an
    /// offscreen `Rgba8UnormSrgb` texture, so a windowless run pays the
    /// same preview work (e.g. the Studio file preview's decode + blit).
    pub fn attach_preview_offscreen(&mut self, width: u32, height: u32) {
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            width: width.max(1),
            height: height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
            desired_maximum_frame_latency: 2,
        };
        let (texture, view) = create_offscreen_output(&self.device, &config);
        self.install_preview(
            PreviewOut::Offscreen { texture, view: Arc::new(view) },
            config,
        );
        log::info!("offscreen preview target attached ({width}x{height})");
    }

    fn install_preview(&mut self, out: PreviewOut, config: wgpu::SurfaceConfiguration) {
        let format = config.format;
        // Same shader as the projector pass, `fs_preview` entry, compiled
        // for the preview surface's own format; uniforms written per present.
        let (extra_layout, pipeline) =
            create_preview_pipeline(&self.device, format, &self.final_bind_group_layout);
        let (file_layout, file_pipeline) = create_file_preview_pipeline(&self.device, format);
        let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview blit uniform"),
            contents: bytemuck::bytes_of(&FinalPassUniforms::identity()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let file_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("file preview uniform"),
            contents: bytemuck::bytes_of(&FilePreviewUniforms::empty()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let make_group = |label: &str, view: &wgpu::TextureView, mix_view: &wgpu::TextureView| {
            create_final_bind_group(
                &self.device,
                &self.final_bind_group_layout,
                label,
                view,
                &self.composite_sampler,
                &buffer,
                mix_view,
                // §5.14 — never the real LUT here (see `warp_dummy_view`).
                &self.warp_dummy_view,
                &self.overlay_view,
            )
        };
        let design_view = self.design_view.as_ref().unwrap_or(&self.composite_view);
        // LIVE binds the design composite as its mix partner: during a TAKE
        // the caller passes the promote mix, so the PROGRAM monitor shows the
        // crossfade the wall gets (mix 0 otherwise — live only). DESIGN's
        // mix is always 0; it binds itself again to satisfy the layout.
        let bind_group_live =
            make_group("preview blit bind group (live)", &self.composite_view, design_view);
        let bind_group_design =
            make_group("preview blit bind group (design)", design_view, design_view);
        let bind_group_program = create_final_bind_group(
            &self.device,
            &self.final_bind_group_layout,
            "preview bind group (program)",
            &self.composite_view,
            &self.composite_sampler,
            &buffer,
            self.design_view.as_ref().unwrap_or(&self.composite_view),
            &self.warp.view,
            &self.overlay_view,
        );
        let extra_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview extra uniform"),
            contents: bytemuck::bytes_of(&PreviewExtraUniforms::new(1.0, 0.0, 1.0)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let reflectance = self.photo_blend.as_ref().map_or(&self.photo_view, |b| &b.lit_view);
        let extra_bind_group =
            create_preview_extra_bind_group(&self.device, &extra_layout, &self.photo_view, reflectance, &extra_buffer);
        let extra_bind_group_blend = self
            .photo_blend
            .as_ref()
            .map(|b| create_preview_extra_bind_group(&self.device, &extra_layout, &b.target_view, reflectance, &extra_buffer));
        self.preview = Some(PreviewTarget {
            out,
            config,
            pipeline,
            file_pipeline,
            file_layout,
            file_buffer,
            bind_group_live,
            bind_group_design,
            bind_group_program,
            buffer,
            extra_layout,
            extra_buffer,
            extra_bind_group,
            extra_bind_group_blend,
            show_blend: self.photo_lit_amount > 0.0,
        });
    }

    pub fn resize_preview(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let Some(pv) = self.preview.as_mut() {
            if pv.config.width == width && pv.config.height == height {
                return;
            }
            pv.config.width = width;
            pv.config.height = height;
            match &mut pv.out {
                PreviewOut::Surface(surface) => surface.configure(&self.device, &pv.config),
                PreviewOut::Offscreen { texture, view } => {
                    let (t, v) = create_offscreen_output(&self.device, &pv.config);
                    *texture = t;
                    *view = Arc::new(v);
                }
            }
        }
    }

    /// The preview's next image. `None` = skip this frame (a swapchain that
    /// was `Lost`/`Outdated` got reconfigured, or its window just got covered).
    fn acquire_preview(pv: &PreviewTarget, device: &wgpu::Device) -> Result<Option<PreviewFrame>, AcquireError> {
        match &pv.out {
            PreviewOut::Surface(surface) => match acquired(surface.get_current_texture()) {
                Ok(frame) => {
                    let view = frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    Ok(Some(PreviewFrame::Surface { frame, view }))
                }
                Err(AcquireError::Lost | AcquireError::Outdated) => {
                    surface.configure(device, &pv.config);
                    Ok(None)
                }
                Err(AcquireError::Occluded) => Ok(None),
                Err(e) => Err(e),
            },
            PreviewOut::Offscreen { view, .. } => Ok(Some(PreviewFrame::Offscreen(Arc::clone(view)))),
        }
    }

    /// Blit onto the preview surface and present. Self-heals
    /// `Lost`/`Outdated` by reconfiguring (frame skipped); other errors are
    /// returned. No-op without an attached preview.
    ///
    /// The caller builds `uniforms` for `input`: a leg's own masters with
    /// the warp off for `Leg` (the per-leg groups bind a dummy LUT, so a
    /// warp flag there is cleared), the projector's exact uniforms for
    /// `Program`.
    ///
    /// §3.1 caveat: the *caller* must ensure the preview view is visible —
    /// `get_current_texture` on an occluded macOS window blocks the render
    /// thread just like the projector swapchain does.
    ///
    /// `write_uniforms = false` skips re-uploading `uniforms` / `extra`
    /// when the caller knows the buffers already hold them (each
    /// `write_buffer` is a staging allocation in wgpu-core).
    pub fn render_preview(
        &self,
        input: PreviewInput,
        mut uniforms: FinalPassUniforms,
        extra: PreviewExtraUniforms,
        write_uniforms: bool,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> Result<(), AcquireError> {
        let Some(pv) = self.preview.as_ref() else {
            return Ok(());
        };
        if write_uniforms {
            if input != PreviewInput::Program {
                uniforms.adjust[3] = 0.0;
            }
            self.queue
                .write_buffer(&pv.buffer, 0, bytemuck::bytes_of(&uniforms));
            self.queue
                .write_buffer(&pv.extra_buffer, 0, bytemuck::bytes_of(&extra));
        }
        let Some(frame) = Self::acquire_preview(pv, &self.device)? else {
            return Ok(());
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview blit encoder"),
            });
        Self::encode_preview_pass(pv, &mut encoder, frame.view(), PreviewDraw::View(input), timestamp_writes);
        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present(&self.queue);
        Ok(())
    }

    /// Studio file preview (P1): upload `source`'s frame at `playhead_sec`
    /// (a no-op for stills) and blit it contain-fit — never a leg. `file`
    /// `None` clears the slot to black. `uniforms` is written only when
    /// `Some` (the caller tracks changes). Returns whether a frame was
    /// submitted, so the caller knows to recycle the source's staging slots.
    pub fn render_preview_file(
        &self,
        file: Option<(&mut crate::video::ImageSource, &wgpu::BindGroup)>,
        playhead_sec: f64,
        uniforms: Option<FilePreviewUniforms>,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> Result<bool, AcquireError> {
        let Some(pv) = self.preview.as_ref() else {
            return Ok(false);
        };
        if let Some(u) = uniforms {
            self.queue.write_buffer(&pv.file_buffer, 0, bytemuck::bytes_of(&u));
        }
        let Some(frame) = Self::acquire_preview(pv, &self.device)? else {
            return Ok(false);
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("file preview encoder"),
            });
        let group = match file {
            Some((source, group)) => {
                source.encode_upload(&mut encoder, playhead_sec, crate::video::ClipWindow::FULL);
                Some(group)
            }
            None => None,
        };
        Self::encode_preview_pass(pv, &mut encoder, frame.view(), PreviewDraw::File(group), timestamp_writes);
        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present(&self.queue);
        Ok(true)
    }

    /// Bind group for the Studio file preview over one opened source's
    /// texture. `None` without an attached preview.
    pub fn file_preview_bind_group(&self, view: &wgpu::TextureView) -> Option<wgpu::BindGroup> {
        let pv = self.preview.as_ref()?;
        Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("file preview bind group"),
            layout: &pv.file_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.image_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pv.file_buffer.as_entire_binding(),
                },
            ],
        }))
    }

    /// The preview blit itself, onto any view in the preview surface's
    /// format — the swapchain frame, or `preview.snapshot`'s offscreen
    /// target. Uniforms must already be written (`render_preview` /
    /// `render_preview_file`). `File(None)` just clears to black.
    fn encode_preview_pass(
        pv: &PreviewTarget,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        draw: PreviewDraw<'_>,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("preview blit pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes,
        });
        match draw {
            PreviewDraw::View(input) => {
                pass.set_pipeline(&pv.pipeline);
                pass.set_bind_group(
                    0,
                    match input {
                        PreviewInput::Leg(Leg::Live) => &pv.bind_group_live,
                        PreviewInput::Leg(Leg::Design) => &pv.bind_group_design,
                        PreviewInput::Program => &pv.bind_group_program,
                    },
                    &[],
                );
                let extra = pv.extra_bind_group_blend.as_ref().filter(|_| pv.show_blend);
                pass.set_bind_group(1, extra.unwrap_or(&pv.extra_bind_group), &[]);
                pass.draw(0..3, 0..1);
            }
            PreviewDraw::File(Some(group)) => {
                pass.set_pipeline(&pv.file_pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.draw(0..3, 0..1);
            }
            PreviewDraw::File(None) => {}
        }
    }

    /// `preview.snapshot`: render exactly what the native preview shows
    /// (same draw, uniforms and weights as the last present) into an
    /// offscreen `width × height` texture in the preview surface's format,
    /// and copy it into a fresh readback buffer. Returns the buffer, its
    /// padded row pitch, and whether the bytes are BGRA. `None` without an
    /// attached preview.
    pub fn encode_preview_snapshot(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        draw: PreviewDraw<'_>,
        width: u32,
        height: u32,
    ) -> Option<(wgpu::Buffer, u32, bool)> {
        let pv = self.preview.as_ref()?;
        let format = pv.config.format;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview snapshot target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self::encode_preview_pass(pv, encoder, &view, draw, None);
        let (buffer, bytes_per_row) = self.encode_readback(encoder, &texture, width, height);
        let bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        Some((buffer, bytes_per_row, bgra))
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

    /// Physical size of the attached preview surface (the slot's drawable).
    pub fn preview_size(&self) -> Option<(u32, u32)> {
        self.preview.as_ref().map(|p| (p.config.width, p.config.height))
    }

    /// Refresh the final-pass uniform: §5.4 output masters + §5.6 promote mix
    /// + §5.14 warp enable and background. Written once per presented frame
    /// (the buffer is 48 bytes; a dirty flag would cost more complexity).
    pub fn write_final_pass(&self, uniforms: &FinalPassUniforms) {
        self.queue
            .write_buffer(&self.final_buffer, 0, bytemuck::bytes_of(uniforms));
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
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("final pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes,
        });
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
    pub fn compile_user_pipeline(&self, pipeline_key: &str, wgsl: &EffectSource) -> Result<EffectPipeline> {
        let body = wgsl;
        build_effect_pipeline(
            &self.device,
            &self.layer_pipeline_layout,
            pipeline_key,
            body,
        )
    }
}

pub(crate) fn create_layer_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("layer bind group layout"),
        entries: &[
            // 0: mask atlas (Texture2DArray<R8>)
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // 1: mask sampler
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // 2: FrameState (shared)
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 3: LayerParams (per pass)
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 4: C5 image input (HAP frame / still; 1×1 dummy when unbound)
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // 5: image sampler
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // 6: a clip fade's outgoing image (1×1 dummy when none is fading)
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // 7 (the old depth map) folded into 11.
            // 8: the layer's memory (shader-memory K2; the 1×1 dummy without one)
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // 9: the layer's bake, `fn prepare` (shader-memory P1; the 1×1 dummy without one)
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // 10: the layer's slots, `fn tick` (K12): `Rgba32Float`, `textureLoad` only,
            // so unfilterable (core: no `float32-filterable` feature needed)
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // 11: the wall bundle (surface reads, S1)
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // 12: the conditioning maps (S2)
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // 13: region distance (S4)
            wgpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

/// A pass's per-layer state textures (shader-memory): binding 8 its memory, 9 its
/// bake, 10 its slots. `None` binds the matching 1×1 dummy.
#[derive(Clone, Copy, Default)]
pub struct PassTextures<'a> {
    pub feedback: Option<&'a wgpu::TextureView>,
    pub prepared: Option<&'a wgpu::TextureView>,
    pub slots: Option<&'a wgpu::TextureView>,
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

/// [`layer_bind_group`] for a chain stage: its mask is white everywhere, at slice 0.
pub fn stage_bind_group(
    gpu: &GpuContext,
    label: &str,
    frame_state: wgpu::BufferBinding<'_>,
    layer_params: wgpu::BufferBinding<'_>,
    image: Option<&wgpu::TextureView>,
    state: PassTextures<'_>,
) -> wgpu::BindGroup {
    bind_group_over(gpu, &gpu.white_mask_view, label, frame_state, layer_params, image, None, state)
}

/// [`layer_bind_group`] for a `canvas` layer: the stage's white mask (slice 0),
/// with the layer's own fade / second-surface image.
pub fn canvas_bind_group(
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
        // COPY_SRC is here pre-emptively for Phase 4's preview-thumbnail
        // readback (architecture review v1 #14) — no readback consumer yet,
        // but adding the flag now means the texture doesn't have to be
        // recreated when one lands.
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("composite sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (tex, view, sampler)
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
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("mask atlas sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (texture, view, sampler)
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

/// An effect's pipelines, from one shader module: `fs_main` into the composite,
/// `fs_update` into its memory when the body defines `fn update(uv)` (shader-memory
/// K1), `fs_tick` into its slots when it defines `fn tick(i)` (K12), `fs_prepare` into
/// its bake when it defines `fn prepare(uv)` (P1). Derefs to the composite pipeline,
/// so a draw reads like any pipeline.
pub struct EffectPipeline {
    pub draw: wgpu::RenderPipeline,
    pub update: Option<wgpu::RenderPipeline>,
    pub tick: Option<wgpu::RenderPipeline>,
    /// `fs_prepare` into a bake (shader-memory P1), when the body defines `fn prepare`.
    pub prepare: Option<wgpu::RenderPipeline>,
}

impl std::ops::Deref for EffectPipeline {
    type Target = wgpu::RenderPipeline;
    fn deref(&self) -> &wgpu::RenderPipeline {
        &self.draw
    }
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

/// One parse of an effect body (shader-memory P0): the composed source, naga's module
/// and what the readers derive from it. Every reader of a body shares this instead of
/// parsing the ~30 KB composed source again: `rpc::validate_wgsl`, bounds inference
/// (`effects::Bounds`), the memory entry, and wgpu itself (`ShaderSource::Naga`).
pub struct ParsedEffect {
    /// prelude + body + main (+ `fs_update` when the body defines `fn update`, +
    /// `fs_tick` when it defines `fn tick`).
    pub source: String,
    pub module: naga::Module,
    /// The body defines `fn update` (K3), so `fs_update` is in `source`.
    pub memory: bool,
    /// The body defines `fn tick` (K12), so `fs_tick` is in `source`.
    pub slots: bool,
    /// The body defines `fn prepare` (P1), so `fs_prepare` is in `source`.
    pub prepare: bool,
    /// `fn effect`'s `mask` argument feeds something (naga's ref counts): what
    /// `Bounds::infer` reads. False when the module fails validation.
    pub mask_used: bool,
}

impl std::fmt::Debug for ParsedEffect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParsedEffect")
            .field("memory", &self.memory)
            .field("slots", &self.slots)
            .field("prepare", &self.prepare)
            .field("mask_used", &self.mask_used)
            .finish()
    }
}

/// Parse a body once: compose ([`compose_shader`] + the entries it needs), parse, and
/// validate for the analyses. `Err` is naga's parse error with the composed source it
/// spans (line mapping: [`prelude_newlines`]).
pub fn parse_effect(body: &str) -> std::result::Result<ParsedEffect, (naga::front::wgsl::ParseError, String)> {
    // Text detection (comment-free, `effects::check_memory`) decides the entry before
    // the one parse; an `update` of the wrong shape is a load error there.
    let memory = crate::effects::check_memory(body).unwrap_or(false);
    let slots = crate::effects::check_slots(body).unwrap_or(false);
    // The same for the bake's writer (P1): its purity is checked on this parse
    // (`effects::check_prepare`).
    let prepare = crate::effects::defines_prepare(body);
    let mut source = compose_shader(body);
    if memory {
        source.push('\n');
        source.push_str(UPDATE_WGSL);
    }
    if slots {
        source.push('\n');
        source.push_str(TICK_WGSL);
    }
    if prepare {
        source.push('\n');
        source.push_str(PREPARE_WGSL);
    }
    let module = match naga::front::wgsl::parse_str(&source) {
        Ok(m) => m,
        Err(e) => return Err((e, source)),
    };
    let mask_used = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .ok()
        .is_some_and(|info| effect_mask_used(&module, &info));
    Ok(ParsedEffect { source, module, memory, slots, prepare, mask_used })
}

/// Does `fn effect`'s second argument feed anything?
fn effect_mask_used(module: &naga::Module, info: &naga::valid::ModuleInfo) -> bool {
    let Some((handle, func)) = module.functions.iter().find(|(_, f)| f.name.as_deref() == Some("effect")) else {
        return false;
    };
    let fi = &info[handle];
    func.expressions
        .iter()
        .any(|(h, e)| matches!(e, naga::Expression::FunctionArgument(1)) && fi[h].ref_count > 0)
}

/// An effect body with its one parse, made on first need and shared by every clone
/// of the `EffectDef` that holds it (and by the background compiler). Never cached
/// by content: an edit is a new `EffectSource`, so it pays exactly one parse.
pub struct EffectSource {
    body: String,
    parsed: std::sync::OnceLock<std::result::Result<Arc<ParsedEffect>, String>>,
}

impl std::fmt::Debug for EffectSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EffectSource").field("bytes", &self.body.len()).finish()
    }
}

impl std::ops::Deref for EffectSource {
    type Target = str;
    fn deref(&self) -> &str {
        &self.body
    }
}

impl EffectSource {
    pub fn new(body: impl Into<String>) -> Arc<Self> {
        Arc::new(Self { body: body.into(), parsed: std::sync::OnceLock::new() })
    }

    /// A body already parsed (`rpc::validate_wgsl`'s parse, handed to the loader).
    pub fn with_parse(body: impl Into<String>, parsed: ParsedEffect) -> Arc<Self> {
        let cell = std::sync::OnceLock::new();
        let _ = cell.set(Ok(Arc::new(parsed)));
        Arc::new(Self { body: body.into(), parsed: cell })
    }

    pub fn body(&self) -> &str {
        &self.body
    }

    /// The parse, made on the first call. `Err` is naga's message, emitted.
    pub fn parsed(&self) -> std::result::Result<&Arc<ParsedEffect>, &str> {
        self.parsed
            .get_or_init(|| parse_effect(&self.body).map(Arc::new).map_err(|(e, src)| e.emit_to_string(&src)))
            .as_ref()
            .map_err(String::as_str)
    }
}

/// Create the render pipeline(s) of an effect from its one parse: `fs_main`, plus
/// `fs_update` for a memory effect. wgpu gets naga's module (`ShaderSource::Naga`), so
/// it doesn't parse the WGSL again; a body that failed to parse never reaches the
/// device (a clean error with file:line instead of a device-level panic).
pub(crate) fn build_effect_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    label: &str,
    effect: &EffectSource,
) -> Result<EffectPipeline> {
    let parsed = effect.parsed().map_err(|msg| {
        let hint = if msg.contains("redefinition") {
            "\n(the effect prelude reserves that name: the surface reads, `MAP_*`, the wall model's `wall_*`, `sample_feedback`; rename yours)"
        } else if msg.contains("fs_update") || msg.contains("update(") {
            "\n(`fn update` is the memory's writer: it must be `fn update(uv: vec2<f32>) -> vec4<f32>`)"
        } else if msg.contains("fs_tick") || msg.contains("tick(") {
            "\n(`fn tick` is the slots' writer: it must be `fn tick(i: u32) -> vec4<f32>`)"
        } else {
            ""
        };
        anyhow::anyhow!("WGSL parse failure in {label}: {msg}{hint}")
    })?;
    let (memory, slots) = (parsed.memory, parsed.slots);

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&format!("effect shader [{label}]")),
        source: wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(parsed.module.clone())),
    });

    let pipeline = |vertex: &str, entry: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!("effect pipeline [{label}] {entry}")),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(vertex),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry),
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
    };
    // Additive blending — the load-bearing decision behind the whole
    // "scene-aware additive projection-mapping" thesis (architecture review
    // v1 #1). Effects return premultiplied RGBA — i.e. `vec4(rgb * a, a)` —
    // and the GPU accumulates `dst += src` so dark pixels stay dark on the
    // projector and stacked layers genuinely add light. The Rgba16Float
    // composite (see `COMPOSITE_FORMAT`) makes overdrive safe; the final sRGB
    // swapchain write clamps to [0, 1].
    let additive = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let draw = pipeline("vs_main", "fs_main", COMPOSITE_FORMAT, Some(wgpu::BlendState { color: additive, alpha: additive }));
    // The memory is replaced, never blended: what `update` returns is the picture.
    // `vs_update` carries the draw's instance index (steps still to run this frame, K13).
    let update = memory.then(|| pipeline("vs_update", "fs_update", MEMORY_FORMAT, None));
    // The slots too (K12): `Rgba32Float` is renderable but never blendable in core.
    let tick = slots.then(|| pipeline("vs_tick", "fs_tick", SLOTS_FORMAT, None));
    // A bake is replaced too, tile by tile (P2).
    let prepare = parsed.prepare.then(|| pipeline("vs_main", "fs_prepare", PREPARED_FORMAT, None));
    Ok(EffectPipeline { draw, update, tick, prepare })
}

/// The prelude every effect compiles against: the catalog's `MAP_*` constants,
/// `effect_prelude.wgsl` and the wall model (`surface_albedo` calls `wall_albedo`).
/// Every name in it is reserved: a shader redefining one fails to compile.
fn full_prelude() -> &'static str {
    static PRELUDE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!(
            "{}\n{PRELUDE_WGSL}\n{}",
            crate::surface::map_constants_wgsl(),
            crate::wall_model::WALL_MODEL_WGSL
        )
    });
    &PRELUDE
}

/// Newlines in the prelude: a body line `n` is line `n + this + 1` of the composed
/// shader (what turns a naga error back into the author's line).
pub fn prelude_newlines() -> u32 {
    full_prelude().bytes().filter(|b| *b == b'\n').count() as u32
}

pub fn compose_shader(effect_body: &str) -> String {
    let prelude = full_prelude();
    let mut s = String::with_capacity(prelude.len() + effect_body.len() + MAIN_WGSL.len() + 4);
    s.push_str(prelude);
    s.push('\n');
    s.push_str(effect_body);
    s.push('\n');
    s.push_str(MAIN_WGSL);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Rust struct must byte-match the WGSL `LayerParams` uniform:
    /// 16 (u32 header) + 8 (seed + pad) + 8 (centroid vec2) + 16 (bbox vec4)
    /// + 128 (params_f) + 64 (params_c) + 16 (image_box) + 16 (image_meta)
    /// + 32 (image_from_*) + 16 (fade) = 320, and 16-aligned throughout.
    #[test]
    fn layer_params_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<LayerParamsGpu>(), 512);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, layer_box), 480);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, memory_meta), 496);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, params_i), 352);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, sdf), 320);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, wall), 336);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, image_from_box), 272);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, fade), 304);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, image_box), 240);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, image_meta), 256);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, centroid_uv), 24);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, bbox_uv), 32);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, params_f), 48);
        assert_eq!(std::mem::offset_of!(LayerParamsGpu, params_c), 176);
    }

    /// `FrameState` in the prelude: ten scalars + depth_bound + pad (48), then
    /// resolution, surface_flags, wall as vec4s.
    #[test]
    fn frame_state_layout_matches_wgsl() {
        assert_eq!(std::mem::offset_of!(FrameStateGpu, depth_bound), 40);
        assert_eq!(std::mem::offset_of!(FrameStateGpu, resolution), 48);
        assert_eq!(std::mem::offset_of!(FrameStateGpu, surface_flags), 64);
        assert_eq!(std::mem::offset_of!(FrameStateGpu, wall), 80);
        assert_eq!(std::mem::size_of::<FrameStateGpu>(), 96);
        let p = PRELUDE_WGSL;
        assert_eq!(std::mem::offset_of!(FrameStateGpu, dt), 44);
        let order = ["depth_bound: f32", "dt: f32", "resolution: vec4<f32>", "surface_flags: vec4<u32>", "wall: vec4<f32>"];
        let at: Vec<usize> = order.iter().map(|f| p.find(f).unwrap_or_else(|| panic!("{f} in the prelude"))).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "FrameState field order");
        assert!(p.find("fade: vec4<f32>").unwrap() < p.find("sdf: vec4<f32>").unwrap());
        assert!(p.find("sdf: vec4<f32>").unwrap() < p.find("    wall: f32,").unwrap());
        assert!(p.find("    wall: f32,").unwrap() < p.find("params_i: array<vec4<f32>, 8>").unwrap());
        assert!(p.find("params_i: array<vec4<f32>, 8>").unwrap() < p.find("layer_box: vec4<f32>").unwrap());
        assert!(p.find("layer_box: vec4<f32>").unwrap() < p.find("memory_meta: vec4<u32>").unwrap());
    }

    /// §5.14 — the bake uniform must byte-match `WarpBake` in
    /// `warp_bake.wgsl`: 3 padded rows (48) + meta vec4 (16) + two
    /// vec4[MAX_POINTS] arrays, 16-aligned throughout.
    #[test]
    fn warp_bake_layout_matches_wgsl() {
        assert_eq!(std::mem::offset_of!(WarpBakeUniforms, counts), 48);
        assert_eq!(std::mem::offset_of!(WarpBakeUniforms, points), 64);
        assert_eq!(
            std::mem::offset_of!(WarpBakeUniforms, weights),
            64 + 16 * MAX_WARP_POINTS
        );
        assert_eq!(
            std::mem::size_of::<WarpBakeUniforms>(),
            64 + 32 * MAX_WARP_POINTS
        );
        // The handle cap is asserted in three places; keep them one number.
        assert_eq!(MAX_WARP_POINTS, crate::alignment::MAX_POINTS);
        assert!(WARP_BAKE_WGSL.contains("const MAX_POINTS: u32 = 64u;"));
    }

    /// The output-side shaders only ever compile on a real device, which is
    /// exactly where a typo is most expensive to discover (mid-show, on a
    /// ladder). naga parses + validates them here for free.
    #[test]
    fn builtin_effect_shader_parses_and_validates() {
        // The prelude (incl. `sample_image`) + built-ins + main, exactly as
        // the device compiles them at boot — and a user body that calls
        // `sample_image` from non-uniform control flow, which only the
        // explicit-LOD sample keeps legal.
        let user = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n\
                    if (mask > 0.5) { return sample_image(uv * 2.0); }\n\
                    return vec4<f32>(0.0);\n}";
        // The `region_*` accessors, and their old `layer_*` names: existing
        // shows' shaders call those and must keep compiling.
        let accessors = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n\
                    let r = region_seed() + f32(region_index() + region_count()) + region_centroid().x + region_bbox().x;\n\
                    let l = layer_seed() + f32(layer_index() + layer_count()) + layer_centroid().x + layer_bbox().x;\n\
                    return vec4<f32>(r + l);\n}";
        // Every surface read (shader-memory S3) and its old aliases compose, from a branch.
        let surface = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n\
                    if (mask < 0.5) { return vec4<f32>(0.0); }\n\
                    var c = surface_lit(uv, 0.0) + surface_dark(uv, 0.01) + surface_albedo(uv, 0.02);\n\
                    c += vec3<f32>(surface_depth(uv, 0.0) + surface_coverage(uv, 0.1) + region_sdf(uv) + region_inset(uv));\n\
                    c += surface_normal(uv, 0.0) + surface_flow(uv, 0.05).xyz + conditioning(MAP_LINEART_XDOG, uv, 0.0).rgb;\n\
                    c += vec3<f32>(f32(depth_bound()) + f32(surface_dark_bound()) + f32(conditioning_bound(MAP_EDGES_CANNY)));\n\
                    c += sample_image_alt(uv).rgb * f32(image_alt_bound()) + vec3<f32>(sample_depth(uv));\n\
                    return vec4<f32>(c, 1.0);\n}";
        for (name, body) in [("builtin", BUILTIN_BODY_WGSL), ("user", user), ("accessors", accessors), ("surface", surface)] {
            let composed = compose_shader(body);
            let module = naga::front::wgsl::parse_str(&composed)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&composed)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));
        }
    }

    /// skill `shader-craft`'s cookbook and state reference promise every block compiles
    /// on this engine: the cookbook's helpers plus each `fn effect` block (the state
    /// reference's carry their own `update` / `tick` / `prepare`), through the real prelude.
    #[test]
    fn cookbook_blocks_compile() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../wzrd_mcp/skills/shader-craft/references");
        let Ok(md) = std::fs::read_to_string(dir.join("cookbook.md")) else { return };
        let state = std::fs::read_to_string(dir.join("state.md")).unwrap_or_default();
        let blocks: Vec<&str> = md.split("```wgsl\n").skip(1).map(|b| b.split("```").next().unwrap_or("")).collect();
        let helpers = blocks.first().copied().unwrap_or("");
        let state_blocks = state.split("```wgsl\n").skip(1).map(|b| b.split("```").next().unwrap_or(""));
        let mut n = 0;
        for body in blocks.iter().skip(1).copied().chain(state_blocks).filter(|b| b.contains("fn effect(")) {
            let composed = compose_shader(&format!("{helpers}\n{body}"));
            let module = naga::front::wgsl::parse_str(&composed)
                .unwrap_or_else(|e| panic!("{}\n{body}", e.emit_to_string(&composed)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{e:?}\n{body}"));
            n += 1;
        }
        assert!(n >= 10, "only {n} cookbook effects found");
    }

    /// The prelude's names are reserved: a shader redefining one fails to parse, and
    /// the error names it.
    #[test]
    fn prelude_names_are_reserved() {
        for name in ["surface_lit", "conditioning_field", "region_sdf", "wall_albedo", "wall_weight", "i_param", "sample_prepared", "MAP_EDGES_CANNY", "load_feedback", "feedback_texel", "slot", "slots_age"] {
            let body = if name.starts_with("MAP_") {
                format!("const {name}: u32 = 7u;\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>(mask); }}")
            } else {
                format!("fn {name}(x: f32) -> f32 {{ return x; }}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>(mask); }}")
            };
            let composed = compose_shader(&body);
            let err = naga::front::wgsl::parse_str(&composed).expect_err(name).emit_to_string(&composed);
            assert!(err.contains("redefinition") && err.contains(name), "{name}: {err}");
        }
    }

    #[test]
    fn output_shaders_parse_and_validate() {
        let final_pass = format!("{}\n{FINAL_PASS_WGSL}", crate::wall_model::WALL_MODEL_WGSL);
        for (name, src) in [
            ("final_pass", final_pass.as_str()),
            ("warp_bake", WARP_BAKE_WGSL),
            ("downscale", DOWNSCALE_WGSL),
            ("file_preview", FILE_PREVIEW_WGSL),
            ("prepare_mips", PREPARE_MIPS_WGSL),
        ] {
            let composed = compose_output_shader(src);
            let module = naga::front::wgsl::parse_str(&composed)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&composed)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));
        }
    }

    /// The bake pass must agree with `alignment::AlignmentSolution::warp` at
    /// every pixel — same projective base, same kernel, and crucially the
    /// **same dest-uv convention**. A Y-flip mismatch between the two renders
    /// as a vertically mirrored warp, which looks plausible enough on a wall
    /// to cost an evening; this catches it on the desk instead.
    ///
    /// Skips (rather than fails) when no adapter is available, so the suite
    /// still runs on a headless box.
    #[test]
    fn baked_lut_matches_the_cpu_model() {
        use crate::alignment::{AlignmentDoc, WarpPoint};

        const W: u32 = 64;
        const H: u32 = 48;

        let Some((device, queue)) = test_device() else {
            eprintln!("no GPU device — skipping baked_lut_matches_the_cpu_model");
            return;
        };

        // Top-vs-bottom asymmetric keystone plus an off-centre handle, so
        // neither a Y flip nor a dropped residual can pass unnoticed.
        let solution = crate::alignment::solve(AlignmentDoc {
            corners: [[0.12, 0.02], [0.94, 0.10], [0.99, 0.88], [0.03, 0.97]],
            points: vec![WarpPoint {
                id: "p1".into(),
                anchor: [0.5, 0.5],
                dest: [0.55, 0.35],
                radius: 0.3,
            }],
            ..Default::default()
        })
        .expect("test doc solves");

        let warp = create_warp_target(&device, W, H);
        queue.write_buffer(
            &warp.buffer,
            0,
            bytemuck::bytes_of(&solution.bake_uniforms()),
        );

        // Rg32Float = 8 B/px; 64 px → 512 B/row, already 256-aligned.
        let bytes_per_row = W * 8;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp LUT readback"),
            size: (bytes_per_row * H) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("warp bake test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &warp.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&warp.pipeline);
            pass.set_bind_group(0, &warp.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &warp.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(H),
                },
            },
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().expect("map callback").expect("map succeeded");
        let data = slice.get_mapped_range().expect("buffer is mapped");
        let texels: &[f32] = bytemuck::cast_slice(&data);

        // The fullscreen triangle interpolates dest uv at the pixel centre,
        // with uv.y increasing downward — same direction as the framebuffer
        // row index. That equivalence is the thing under test.
        let mut worst = 0.0f32;
        for y in 0..H {
            for x in 0..W {
                let uv = [
                    (x as f32 + 0.5) / W as f32,
                    (y as f32 + 0.5) / H as f32,
                ];
                let want = solution.warp(uv);
                let i = ((y * W + x) * 2) as usize;
                let got = [texels[i] + uv[0], texels[i + 1] + uv[1]];
                worst = worst
                    .max((got[0] - want[0]).abs())
                    .max((got[1] - want[1]).abs());
            }
        }
        drop(data);
        readback.unmap();
        assert!(
            worst < 2e-4,
            "baked LUT diverges from the CPU model by {worst} in source uv"
        );
    }

    /// Headless adapter+device, or `None` on a machine without one.
    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = crate::gpu::new_instance();
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .ok()?;
        pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("render-core test device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            },
        ))
        .ok()
    }

    /// f32 → f16 bits. Exact for the dyadic values this test uploads.
    fn f16(v: f32) -> u16 {
        let x = v.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
        let mant = ((x >> 13) & 0x03ff) as u16;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | mant
        }
    }

    /// The other half of the Y-flip trap: `baked_lut_matches_the_cpu_model`
    /// proves the LUT holds the right offsets, this proves the **final pass
    /// reads them at the right texel and in the right direction** — and that
    /// out-of-source pixels get the background rather than a wrapped sample.
    ///
    /// The warp under test is a pure +0.25 translation in dest space, so every
    /// output pixel must show the composite from exactly 16 texels to its left
    /// (at 64 px wide) and the left quarter must be pure background. A
    /// vertical flip anywhere in the chain moves the sampled row and fails.
    #[test]
    fn final_pass_samples_through_the_warp() {
        warp_sample_case(false, 64, 64);
    }

    /// D4: the preview's program view reads the projector-sized LUT **by uv**
    /// from a target of a different size, and lands on the same image.
    #[test]
    fn program_preview_samples_through_the_warp_at_another_size() {
        // 128-px LUT read from a 64-px target (rows stay 256-byte aligned).
        warp_sample_case(true, 128, 64);
    }

    /// Composite and LUT are `n` px square. `preview = false`: the
    /// projector pipeline (`fs_main`, LUT by pixel) at the LUT's own size.
    /// `preview = true`: the preview pipeline (`fs_preview`, LUT by uv) at
    /// `out` px, light only, no dim.
    fn warp_sample_case(preview: bool, n: u32, out: u32) {
        use crate::alignment::AlignmentDoc;

        assert!(preview || out == n, "the projector pass indexes the LUT by pixel");

        // Corners translated +0.25 in x ⇒ W(dest) = dest − (0.25, 0).
        let solution = crate::alignment::solve(AlignmentDoc {
            corners: [[0.25, 0.0], [1.25, 0.0], [1.25, 1.0], [0.25, 1.0]],
            background: "#ffffff".into(),
            ..Default::default()
        })
        .expect("translation solves");
        let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
            .with_warp(true, solution.background_linear);
        let Some(px) = render_final_case(FinalCase {
            composite: (n, n),
            lut: (n, n),
            out: (out, out),
            preview,
            bake: solution.bake_uniforms(),
            uniforms,
        }) else {
            eprintln!("no GPU device — skipping warp sample case (preview={preview})");
            return;
        };
        // Texel t of the composite holds t/N at its centre, so a bilinear
        // sample at source u reads u − 0.5/N. Output pixel x sits at dest
        // u = (x+½)/out and samples source u − 0.25 (the translation). At
        // out == N that is exactly 16 texels to the left; a vertical flip
        // anywhere in the chain moves the sampled row and fails.
        let quarter = out / 4;
        for y in [1u32, out / 8, out / 2, out - 2] {
            for x in [quarter + 1, quarter + 5, out - 1] {
                let got = px(x, y);
                let want_r = (x as f32 + 0.5) / out as f32 - 0.25 - 0.5 / n as f32;
                let want_g = (y as f32 + 0.5) / out as f32 - 0.5 / n as f32;
                assert!(
                    (got[0] - want_r).abs() < 0.015,
                    "({x},{y}) column: got r={} want {want_r}",
                    got[0]
                );
                assert!(
                    (got[1] - want_g).abs() < 0.015,
                    "({x},{y}) row (Y flip?): got g={} want {want_g}",
                    got[1]
                );
            }
        }
        // Left quarter maps outside the composite ⇒ background, not a wrap.
        for y in [0u32, out / 2, out - 1] {
            for x in [0u32, quarter / 2, quarter - 2] {
                assert_background(px(x, y), x, y);
            }
        }
    }

    fn assert_background(got: [f32; 3], x: u32, y: u32) {
        assert!(
            got[0] > 0.98 && got[1] > 0.98 && got[2] > 0.98,
            "({x},{y}) should be background white, got {got:?}"
        );
    }

    /// §2.8 output flip — `flip_h` mirrors the projector output, and it is
    /// applied in dest space **before** the LUT lookup. The warp is the same
    /// +0.25 translation as above, so the order is observable: flip-first
    /// puts the background quarter on the *right* (the wall-space image,
    /// mirrored as a whole); flipping the composite uv after the warp would
    /// leave it on the left. Rows must be untouched.
    /// Output px per axis for the edge-fade cases; both multiples of 64.
    const FADE_OUT: (u32, u32) = (128, 64);

    /// One final pass over the coordinate-coded composite: red rises across x
    /// and green down y, so the right and bottom edges are the ones that show
    /// a fade.
    fn edge_case(uniforms: FinalPassUniforms, preview: bool) -> Option<impl Fn(u32, u32) -> [f32; 3]> {
        render_final_case(FinalCase {
            composite: FADE_OUT,
            lut: FADE_OUT,
            out: FADE_OUT,
            preview,
            bake: WarpBakeUniforms::zeroed(),
            uniforms,
        })
    }

    #[test]
    fn edge_fade_is_black_at_the_raster_edge_and_clear_past_its_width() {
        for preview in [false, true] {
            // 0.25 of mean(128, 64) = 24 px on both axes.
            let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0).with_warp(false, [0.0; 3]);
            let plain = uniforms;
            let faded = uniforms.with_edge_fade(0.25, FADE_OUT);
            assert_eq!(faded.edge[0], 24.0 / 128.0);
            assert_eq!(faded.edge[1], 24.0 / 64.0);
            let (Some(p), Some(f)) = (edge_case(plain, preview), edge_case(faded, preview)) else {
                eprintln!("no GPU device — skipping edge fade case");
                return;
            };
            let (w, h) = FADE_OUT;
            // Every outermost pixel reaches black; red rises across x so the
            // right edge is the informative one, green across y the bottom.
            for y in [0, h / 2, h - 1] {
                assert!(f(w - 1, y)[0] < 0.01, "right edge {y}: {:?}", f(w - 1, y));
            }
            for x in [0, w / 2, w - 1] {
                assert!(f(x, h - 1)[1] < 0.01, "bottom edge {x}: {:?}", f(x, h - 1));
            }
            // The same px width on both axes, and nothing touched past it.
            for d in [24u32, 30] {
                let (x, y) = (w - 1 - d, h / 2);
                assert!((f(x, y)[0] - p(x, y)[0]).abs() < 0.01, "x inset {d}");
                let (x, y) = (w / 2, h - 1 - d);
                assert!((f(x, y)[1] - p(x, y)[1]).abs() < 0.01, "y inset {d}");
            }
            // In between it climbs monotonically, and it dims more than a plain
            // S-curve in linear light would: half way across is well under half
            // a linear gain, because the ramp is even to the eye, not the meter.
            let across: Vec<f32> = (0..24).map(|d| f(w - 1 - d, h / 2)[0]).collect();
            assert!(across.windows(2).all(|a| a[0] <= a[1] + 0.005), "{across:?}");
            let gain = f(w - 1 - 12, h / 2)[0] / p(w - 1 - 12, h / 2)[0];
            assert!((0.15..0.35).contains(&gain), "half way: {gain}");
        }
    }

    /// The rectangle the audience sees is wherever the light stops: with the
    /// corners pulled in, or letterboxed, that's the content's own edge.
    #[test]
    fn edge_fade_follows_the_content_rect_inside_the_raster() {
        let (w, _) = FADE_OUT;
        // Fit: a 4:1 composite on 2:1 output leaves bars above and below.
        let rect = crate::alignment::fit_rect(crate::alignment::FitMode::Fit, (128, 32), FADE_OUT);
        let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
            .with_warp(false, [0.0; 3])
            .with_output_transform(false, false, rect)
            .with_edge_fade(0.05, FADE_OUT);
        let Some(px) = render_final_case(FinalCase {
            composite: (128, 32),
            lut: FADE_OUT,
            out: FADE_OUT,
            preview: false,
            bake: WarpBakeUniforms::zeroed(),
            uniforms,
        }) else {
            eprintln!("no GPU device — skipping edge fade rect case");
            return;
        };
        // Band is y in [16, 48). Its lower edge is dark though far from the
        // raster's, and the fade is clear again a ramp (4.8 px) further in.
        assert!(px(w / 2, 47)[1] < 0.02, "band edge: {:?}", px(w / 2, 47));
        assert!(px(w / 2, 40)[1] > 0.5, "inside the band: {:?}", px(w / 2, 40));
    }

    /// The line patterns are for lining the source rect up against the wall and
    /// white is for photographing the full throw: a fade would hide both.
    #[test]
    fn edge_fade_leaves_test_patterns_alone() {
        for mode in [2.0, 4.0] {
            let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
                .with_warp(false, [0.0; 3])
                .with_pattern(mode, 0.05, 8.0)
                .with_edge_fade(0.25, FADE_OUT);
            let Some(px) = edge_case(uniforms, false) else {
                eprintln!("no GPU device — skipping edge fade pattern case");
                return;
            };
            assert!(px(0, 32)[0] > 0.99, "mode {mode}: {:?}", px(0, 32));
        }
    }

    #[test]
    fn flip_h_mirrors_the_final_pass_before_the_warp() {
        const N: u32 = 64;
        let solution = crate::alignment::solve(crate::alignment::AlignmentDoc {
            corners: [[0.25, 0.0], [1.25, 0.0], [1.25, 1.0], [0.25, 1.0]],
            background: "#ffffff".into(),
            ..Default::default()
        })
        .unwrap();
        let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
            .with_warp(true, solution.background_linear)
            .with_output_transform(true, false, ([1.0, 1.0], [0.0, 0.0]));
        let Some(px) = render_final_case(FinalCase {
            composite: (N, N),
            lut: (N, N),
            out: (N, N),
            preview: false,
            bake: solution.bake_uniforms(),
            uniforms,
        }) else {
            eprintln!("no GPU device — skipping flip_h case");
            return;
        };
        for y in [1u32, N / 2, N - 2] {
            // Output x shows wall pixel N−1−x, which samples source
            // (N−1−x + ½)/N − 0.25.
            for x in [0u32, 5, N / 2, N - N / 4 - 2] {
                let got = px(x, y);
                let mx = (N - 1 - x) as f32;
                let want_r = (mx + 0.5) / N as f32 - 0.25 - 0.5 / N as f32;
                let want_g = (y as f32 + 0.5) / N as f32 - 0.5 / N as f32;
                assert!((got[0] - want_r).abs() < 0.015, "({x},{y}) r={} want {want_r}", got[0]);
                assert!((got[1] - want_g).abs() < 0.015, "({x},{y}) g={} want {want_g}", got[1]);
            }
            for x in [N - N / 4 + 1, N - 1] {
                assert_background(px(x, y), x, y);
            }
        }
    }

    /// `flip_v` mirrors rows, and both flips apply with the warp **off**
    /// (they describe the projector, not the warp).
    #[test]
    fn flip_v_mirrors_rows_with_the_warp_disabled() {
        const N: u32 = 64;
        let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
            .with_warp(false, [0.0; 3])
            .with_output_transform(false, true, ([1.0, 1.0], [0.0, 0.0]));
        let Some(px) = render_final_case(FinalCase {
            composite: (N, N),
            lut: (N, N),
            out: (N, N),
            preview: false,
            bake: WarpBakeUniforms::zeroed(),
            uniforms,
        }) else {
            eprintln!("no GPU device — skipping flip_v case");
            return;
        };
        for (x, y) in [(3u32, 0u32), (10, 9), (40, 33), (60, 63)] {
            let got = px(x, y);
            let want_r = x as f32 / N as f32;
            let want_g = (N - 1 - y) as f32 / N as f32;
            assert!((got[0] - want_r).abs() < 0.015, "({x},{y}) r={} want {want_r}", got[0]);
            assert!((got[1] - want_g).abs() < 0.015, "({x},{y}) g={} want {want_g}", got[1]);
        }
    }

    /// §2.8 `fit: "fit"` — a 2:1 composite on a square output letterboxes:
    /// the top and bottom quarters are background bars, the middle half
    /// shows the whole composite at its own aspect. Warp off on purpose (fit
    /// is enabled-independent). The program view (`fs_preview`) gets the
    /// same fit but **not** the flip, which is set here to prove it.
    #[test]
    fn fit_letterboxes_with_background_bars() {
        fit_case(false);
    }

    #[test]
    fn program_preview_applies_fit_but_not_flip() {
        fit_case(true);
    }

    fn fit_case(preview: bool) {
        let (cw, ch) = (64u32, 32u32);
        const OUT: u32 = 64;
        let rect = crate::alignment::fit_rect(crate::alignment::FitMode::Fit, (cw, ch), (OUT, OUT));
        let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
            .with_warp(false, [1.0; 3])
            .with_output_transform(preview, false, rect);
        let Some(px) = render_final_case(FinalCase {
            composite: (cw, ch),
            lut: (OUT, OUT),
            out: (OUT, OUT),
            preview,
            bake: WarpBakeUniforms::zeroed(),
            uniforms,
        }) else {
            eprintln!("no GPU device — skipping fit case (preview={preview})");
            return;
        };
        for x in [0u32, 20, OUT - 1] {
            for y in [0u32, 8, 14, 50, OUT - 1] {
                assert_background(px(x, y), x, y);
            }
            // Inside the bar-free band: composite uv = ((x+½)/64, (s.y − ¼)·2).
            for y in [17u32, 32, 46] {
                let got = px(x, y);
                let want_r = (x as f32 + 0.5) / OUT as f32 - 0.5 / cw as f32;
                let cy = ((y as f32 + 0.5) / OUT as f32 - 0.25) * 2.0;
                let want_g = cy - 0.5 / ch as f32;
                assert!((got[0] - want_r).abs() < 0.02, "({x},{y}) r={} want {want_r} (flipped?)", got[0]);
                assert!((got[1] - want_g).abs() < 0.02, "({x},{y}) g={} want {want_g}", got[1]);
                assert!(got[2] < 0.02, "({x},{y}) should be composite, got {got:?}");
            }
        }
    }

    struct FinalCase {
        /// Composite px; texel (x, y) carries (x/w, y/h) in (r, g).
        composite: (u32, u32),
        /// Warp LUT px (`fs_main` indexes it by pixel, so == `out` there).
        lut: (u32, u32),
        /// Target px; width a multiple of 64 (256-byte readback rows).
        out: (u32, u32),
        /// `fs_preview` (light only, no dim) instead of `fs_main`.
        preview: bool,
        bake: WarpBakeUniforms,
        uniforms: FinalPassUniforms,
    }

    /// Bake the LUT, run one final pass (projector or preview entry), read
    /// the linear RGB back. `None` without a GPU adapter.
    fn render_final_case(case: FinalCase) -> Option<impl Fn(u32, u32) -> [f32; 3]> {
        render_final_case_over(case, [0, 0, 0, 0])
    }

    /// [`render_final_case`] with a 1×1 `overlay` image bound.
    fn render_final_case_over(case: FinalCase, overlay: [u8; 4]) -> Option<impl Fn(u32, u32) -> [f32; 3]> {
        let (device, queue) = test_device()?;
        let (cw, ch) = case.composite;
        let (ow, oh) = case.out;

        // Composite: texel (x, y) carries its own coordinates as (r, g), so a
        // sample landing on the wrong texel is self-identifying.
        let size = wgpu::Extent3d { width: cw, height: ch, depth_or_array_layers: 1 };
        let composite = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test composite"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COMPOSITE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut texels = Vec::with_capacity((cw * ch * 4) as usize);
        for y in 0..ch {
            for x in 0..cw {
                texels.push(f16(x as f32 / cw as f32));
                texels.push(f16(y as f32 / ch as f32));
                texels.push(f16(0.0));
                texels.push(f16(1.0));
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &composite,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cw * 8),
                rows_per_image: Some(ch),
            },
            size,
        );
        let composite_view = composite.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let warp = create_warp_target(&device, case.lut.0, case.lut.1);
        queue.write_buffer(&warp.buffer, 0, bytemuck::bytes_of(&case.bake));

        // Non-sRGB target so the readback is the shader's own linear values.
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test output"),
            size: wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&Default::default());

        let (bgl, final_pipeline) = create_final_pipeline(&device, wgpu::TextureFormat::Rgba8Unorm);
        let (extra_bgl, preview_pipeline) =
            create_preview_pipeline(&device, wgpu::TextureFormat::Rgba8Unorm, &bgl);
        let (_photo, photo_view) = create_photo_texture(&device, &queue, 1, 1, &[0, 0, 0, 255]);
        let extra_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test preview extra"),
            contents: bytemuck::bytes_of(&PreviewExtraUniforms::new(1.0, 0.0, 1.0)),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let extra_group = create_preview_extra_bind_group(&device, &extra_bgl, &photo_view, &photo_view, &extra_buf);
        let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test final uniform"),
            contents: bytemuck::bytes_of(&case.uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let (_overlay, overlay_view) = create_photo_texture(&device, &queue, 1, 1, &overlay);
        let bind_group = create_final_bind_group(
            &device,
            &bgl,
            "test final bind group",
            &composite_view,
            &sampler,
            &ubuf,
            &composite_view, // mix is 0
            &warp.view,
            &overlay_view,
        );

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test readback"),
            size: (ow * oh * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test bake"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &warp.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&warp.pipeline);
            pass.set_bind_group(0, &warp.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test final"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: None,
            });
            if case.preview {
                pass.set_pipeline(&preview_pipeline);
                pass.set_bind_group(1, &extra_group, &[]);
            } else {
                pass.set_pipeline(&final_pipeline);
            }
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ow * 4),
                    rows_per_image: Some(oh),
                },
            },
            wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().expect("map callback").expect("map succeeded");
        let data = slice.get_mapped_range().expect("buffer is mapped").to_vec();
        readback.unmap();
        Some(move |x: u32, y: u32| -> [f32; 3] {
            let i = ((y * ow + x) * 4) as usize;
            [
                data[i] as f32 / 255.0,
                data[i + 1] as f32 / 255.0,
                data[i + 2] as f32 / 255.0,
            ]
        })
    }

    /// The cached wall photo: a linear-light mix (a sRGB-space or double-encoded
    /// mix would land elsewhere), row 0 staying row 0 (the preview samples it
    /// exactly like the photos, so a flip here would mirror the wall).
    #[test]
    fn photo_blend_bakes_a_geometric_mix_without_flipping() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no GPU device — skipping photo blend case");
            return;
        };
        let srgb = |l: f32| ((if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }) * 255.0).round();
        // One column, two rows. Top row: black → sRGB 188 (≈ 0.50 linear).
        // Bottom row: sRGB 188 in both, so it must not move.
        let dark = [0, 0, 0, 255, 188, 188, 188, 255];
        let lit = [188, 188, 188, 255, 188, 188, 188, 255];
        let (dark_tex, dark_view) = create_photo_texture(&device, &queue, 1, 2, &dark);
        let (lit_tex, lit_view) = create_photo_texture(&device, &queue, 1, 2, &lit);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut blend =
            create_photo_blend(&device, &dark_view, dark_tex.size(), lit_tex, lit_view, 0.5, &sampler);
        encode_photo_blend_bake(&device, &queue, &mut blend, 0.5, None);

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test readback"),
            size: 512,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            blend.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(2) },
            },
            blend.target.size(),
        );
        queue.submit(std::iter::once(encoder.finish()));
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map succeeded"));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = slice.get_mapped_range().expect("buffer is mapped");

        let linear_188 = ((188.0f32 / 255.0 + 0.055) / 1.055).powf(2.4);
        // Geometric from the black floor: √(floor · lit), far below the 0.25 a
        // linear mix would give.
        let want_top = srgb((linear_188 / 4096.0).sqrt());
        assert!((data[0] as f32 - want_top).abs() <= 1.0, "top row {} want {want_top}", data[0]);
        assert!((data[256] as f32 - 188.0).abs() <= 1.0, "bottom row {} want 188", data[256]);
    }

    /// `overlay.set` in the final pass itself. It's in source space, so it moves
    /// with the warp; it replaces pixels past the masters and the edge fade; and
    /// opacity mixes with what's under it.
    #[test]
    fn overlay_replaces_pixels_in_source_space_past_masters_and_edge_fade() {
        use crate::alignment::AlignmentDoc;
        let n = 64;
        let identity = WarpBakeUniforms::zeroed();
        let case = |bake: WarpBakeUniforms, uniforms: FinalPassUniforms| FinalCase {
            composite: (n, n),
            lut: (n, n),
            out: (n, n),
            preview: false,
            bake,
            uniforms,
        };
        // A rect over source x 0.25..0.5, y 0.25..0.5.
        let rect = Some(([0.25, 0.25, 4.0, 4.0], 1.0));
        const WHITE: [u8; 4] = [255; 4];
        const BLACK: [u8; 4] = [0, 0, 0, 255];
        let (inside, outside) = ((24, 24), (48, 48));

        // Brightness 0: the composite is gone, the overlay is at full.
        let dark = FinalPassUniforms::new(0.0, 1.0, 0.0).with_overlay(rect);
        let Some(px) = render_final_case_over(case(identity, dark), WHITE) else {
            eprintln!("no GPU device — skipping overlay case");
            return;
        };
        assert!(px(inside.0, inside.1).iter().all(|v| *v > 0.99), "{:?}", px(inside.0, inside.1));
        assert!(px(outside.0, outside.1).iter().all(|v| *v < 0.01));

        // Opaque black over a lit composite stays black: this is the QR's whole point.
        let lit = FinalPassUniforms::new(1.0, 1.0, 0.0).with_overlay(rect);
        let px = render_final_case_over(case(identity, lit), BLACK).unwrap();
        assert!(px(inside.0, inside.1).iter().all(|v| *v < 0.01), "{:?}", px(inside.0, inside.1));
        assert!(px(outside.0, outside.1)[0] > 0.5, "the composite shows outside the rect");

        // Opacity 0.5: half of what's under it.
        let half = FinalPassUniforms::new(1.0, 1.0, 0.0).with_overlay(Some(([0.25, 0.25, 4.0, 4.0], 0.5)));
        let px = render_final_case_over(case(identity, half), BLACK).unwrap();
        let want = 0.5 * (inside.0 as f32 + 0.5 - 0.5) / n as f32;
        assert!((px(inside.0, inside.1)[0] - want).abs() < 0.02, "{:?} want {want}", px(inside.0, inside.1));

        // The edge fade darkens the composite at the raster's edge, not the overlay.
        let corner = Some(([0.0, 0.0, 4.0, 4.0], 1.0));
        let faded = FinalPassUniforms::new(1.0, 1.0, 0.0).with_edge_fade(0.25, (n, n)).with_overlay(corner);
        let px = render_final_case_over(case(identity, faded), WHITE).unwrap();
        assert!(px(1, 1).iter().all(|v| *v > 0.99), "{:?}", px(1, 1));

        // Corners translated +0.25 in x: source x 0.25..0.5 lands at dest x 0.5..0.75.
        let solution = crate::alignment::solve(AlignmentDoc {
            corners: [[0.25, 0.0], [1.25, 0.0], [1.25, 1.0], [0.25, 1.0]],
            ..Default::default()
        })
        .expect("translation solves");
        let warped = FinalPassUniforms::new(0.0, 1.0, 0.0).with_warp(true, solution.background_linear).with_overlay(rect);
        let px = render_final_case_over(case(solution.bake_uniforms(), warped), WHITE).unwrap();
        assert!(px(40, 24).iter().all(|v| *v > 0.99), "moved with the warp: {:?}", px(40, 24));
        assert!(px(24, 24).iter().all(|v| *v < 0.01), "left its old place: {:?}", px(24, 24));
    }

    #[test]
    fn final_pass_uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<FinalPassUniforms>(), 128);
        assert_eq!(std::mem::offset_of!(FinalPassUniforms, background), 16);
        assert_eq!(std::mem::offset_of!(FinalPassUniforms, pattern), 32);
        assert_eq!(std::mem::offset_of!(FinalPassUniforms, fit), 48);
        assert_eq!(std::mem::offset_of!(FinalPassUniforms, flip), 64);
        assert_eq!(std::mem::offset_of!(FinalPassUniforms, edge), 80);
        assert_eq!(std::mem::offset_of!(FinalPassUniforms, overlay_rect), 96);
        assert_eq!(std::mem::offset_of!(FinalPassUniforms, overlay_mix), 112);
        // Identity output transform: no flip, unit fit rect.
        assert_eq!(FinalPassUniforms::identity().fit, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(FinalPassUniforms::identity().flip, [0.0; 4]);
        // Defaults never enable the warp: the per-leg preview groups bind a
        // 1×1 dummy LUT (`render_preview` also clears the flag for them).
        assert_eq!(FinalPassUniforms::identity().adjust[3], 0.0);
        assert_eq!(FinalPassUniforms::new(0.5, 1.0, 0.0).adjust[3], 0.0);
        assert_eq!(std::mem::size_of::<PreviewExtraUniforms>(), 64);
        // The legacy weights stay in charge until a surface amount is set.
        assert_eq!(PreviewExtraUniforms::new(1.0, 0.0, 1.0).with_surface(None, 0.2, 0.25, Default::default()).surface[2], 0.0);
        assert_eq!(PreviewExtraUniforms::new(1.0, 0.0, 1.0).with_surface(Some(2.0), 0.2, 0.25, Default::default()).surface[0], 1.0);
        // sRGB mid-grey (128) is ~0.216 linear.
        assert!((mean_linear_luma(&[128, 128, 128, 255]) - 0.216).abs() < 0.01);
        // The wall's luminance ignores what no mask covers (a bright sky) and
        // falls back to the whole frame when the masks cover nothing.
        let n = crate::pack::COVERAGE_GRID;
        let (mut photo, mut coverage) = (vec![255u8; n * n * 4], vec![0u8; n * n]);
        for i in 0..n * n / 2 {
            photo[i * 4..i * 4 + 3].copy_from_slice(&[128, 128, 128]);
            coverage[i] = 255;
        }
        assert!((wall_luma(&photo, n as u32, n as u32, &coverage) - 0.216).abs() < 0.01);
        assert!(wall_luma(&photo, n as u32, n as u32, &vec![0u8; n * n]) > 0.5);
    }
}

fn create_final_pipeline(
    device: &wgpu::Device,
    swapchain_format: wgpu::TextureFormat,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("final pass bind group layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // §5.6 — the design-leg composite (or the live view again in
            // single-leg mode / preview blits, where mix is 0).
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // §5.14 — the baked offset LUT. Non-filterable on purpose: it is
            // only ever `textureLoad`ed, which is what keeps a 32-bit float
            // format on core wgpu.
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // `overlay.set`'s image.
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });

    let source = final_pass_shader();
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("final pass shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("final pass pipeline layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("final pass pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: swapchain_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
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
    });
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
        ],
    })
}

/// GPU thumbnail for the JPEG `preview` channel (D5): samples a composite
/// into a small `Rgba8UnormSrgb` target with a 3×3 bilinear-tap box filter
/// (`downscale.wgsl`), so the readback is ~230 KB of display-ready sRGB
/// bytes instead of the full linear f16 composite.
pub struct Downscaler {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Reused while the size holds.
    target: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    /// Bind group over the last source composite, reused while the source
    /// texture is the same object (a resize or leg change re-keys it).
    source_group: Option<(wgpu::Texture, wgpu::BindGroup)>,
}

pub const THUMB_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

impl Downscaler {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("downscale bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("downscale shader"),
            source: wgpu::ShaderSource::Wgsl(compose_output_shader(DOWNSCALE_WGSL).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("downscale pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("downscale pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: THUMB_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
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
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("downscale sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            pipeline,
            layout,
            sampler,
            target: None,
            source_group: None,
        }
    }

    /// Encode `src` → a `width × height` thumbnail. Returns the target
    /// texture (to copy out of).
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> &wgpu::Texture {
        if !matches!(self.target, Some((_, _, w, h)) if w == width && h == height) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("preview thumbnail"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: THUMB_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.target = Some((texture, view, width, height));
        }
        if !matches!(&self.source_group, Some((held, _)) if held == src) {
            let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("downscale bind group"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.source_group = Some((src.clone(), group));
        }
        let (texture, view, _, _) = self.target.as_ref().expect("target just ensured");
        let (_, group) = self.source_group.as_ref().expect("source group just ensured");
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("downscale pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        texture
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.target
            .as_ref()
            .map_or(0, |(t, ..)| crate::perf::texture_bytes(t))
    }
}

/// The native preview's pipeline: the final-pass shader's `fs_preview`
/// entry with group 0 = the final-pass layout (shared bind groups) and a
/// preview-only group 1 (surface photo + `PreviewExtraUniforms`).
fn create_preview_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    final_bgl: &wgpu::BindGroupLayout,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let extra_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("preview extra bind group layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("preview shader"),
        source: wgpu::ShaderSource::Wgsl(final_pass_shader().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("preview pipeline layout"),
        bind_group_layouts: &[Some(final_bgl), Some(&extra_bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("preview pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_preview"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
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
    });
    (extra_bgl, pipeline)
}

/// Studio file preview (P1): `fs_file` over one source texture + its
/// contain-fit uniform. Group 0 = (texture, sampler, uniform).
fn create_file_preview_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("file preview bind group layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("file preview shader"),
        source: wgpu::ShaderSource::Wgsl(compose_output_shader(FILE_PREVIEW_WGSL).into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("file preview pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("file preview pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_file"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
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
    });
    (layout, pipeline)
}

fn create_preview_extra_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    photo_view: &wgpu::TextureView,
    reflectance_view: &wgpu::TextureView,
    extra: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("preview extra bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(photo_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: extra.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(reflectance_view),
            },
        ],
    })
}

/// The dark↔lit bake: its pipeline, uniform and target, sized to hold the
/// larger photo per axis. `lit` is kept for `owned_bytes`.
fn create_photo_blend(
    device: &wgpu::Device,
    dark_view: &wgpu::TextureView,
    dark_size: wgpu::Extent3d,
    lit: wgpu::Texture,
    lit_view: wgpu::TextureView,
    lit_wall_luma: f32,
    sampler: &wgpu::Sampler,
) -> PhotoBlend {
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    let lit_size = lit.size();
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("surface photo dark-lit mix"),
        size: wgpu::Extent3d {
            width: dark_size.width.max(lit_size.width),
            height: dark_size.height.max(lit_size.height),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("photo blend uniform"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let photo_entry = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("photo blend bind group layout"),
        entries: &[
            photo_entry(0),
            photo_entry(1),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("photo blend bind group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(dark_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lit_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: uniform.as_entire_binding() },
        ],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("photo blend shader"),
        source: wgpu::ShaderSource::Wgsl(compose_output_shader(PHOTO_BLEND_WGSL).into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("photo blend pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("photo blend pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_photo_blend"),
            targets: &[Some(wgpu::ColorTargetState {
                format: FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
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
    });
    PhotoBlend { lit, lit_view, lit_wall_luma, target, target_view, uniform, pipeline, bind_group, baked: None }
}

fn encode_photo_blend_bake(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    blend: &mut PhotoBlend,
    amount: f32,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    queue.write_buffer(&blend.uniform, 0, bytemuck::bytes_of(&[amount, 0.0, 0.0, 0.0]));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("photo blend bake"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("photo blend bake pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &blend.target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes,
        });
        pass.set_pipeline(&blend.pipeline);
        pass.set_bind_group(0, &blend.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    queue.submit(std::iter::once(encoder.finish()));
    blend.baked = Some(amount);
}

/// The surface photo as `Rgba8UnormSrgb` (sampling linearizes it).
/// `rgba` is tightly packed, `width × height × 4` bytes.
/// The photo's mean linear luminance under `coverage` (`LoadedPack::coverage`),
/// or over the whole frame when the masks cover nothing.
pub(crate) fn wall_luma(rgba: &[u8], width: u32, height: u32, coverage: &[u8]) -> f32 {
    let n = crate::pack::COVERAGE_GRID;
    let (w, h) = (width as usize, height as usize);
    let (mut sum, mut weight) = (0.0f64, 0.0f64);
    for (i, &c) in coverage.iter().enumerate() {
        let (x, y) = ((i % n) * w / n, (i / n) * h / n);
        let p = &rgba[(y * w + x) * 4..(y * w + x) * 4 + 3];
        sum += c as f64 * linear_luma(p) as f64;
        weight += c as f64;
    }
    if weight > 0.0 { (sum / weight) as f32 } else { mean_linear_luma(rgba) }
}

fn linear_luma(p: &[u8]) -> f32 {
    let lin = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * lin(p[0]) + 0.7152 * lin(p[1]) + 0.0722 * lin(p[2])
}

/// Mean linear-light luminance of tightly packed sRGB RGBA8 pixels, sampled
/// on a sparse grid (a photo is megapixels; the mean needs a few thousand).
fn mean_linear_luma(rgba: &[u8]) -> f32 {
    let px = rgba.len() / 4;
    let step = (px / 4096).max(1);
    let (mut sum, mut n) = (0.0f64, 0u32);
    for i in (0..px).step_by(step) {
        sum += linear_luma(&rgba[i * 4..i * 4 + 3]) as f64;
        n += 1;
    }
    if n == 0 { 0.18 } else { (sum / n as f64) as f32 }
}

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
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("warp bake uniform"),
        contents: bytemuck::bytes_of(&WarpBakeUniforms::zeroed()),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("warp bake bind group"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });

    let source = compose_output_shader(WARP_BAKE_WGSL);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("warp bake shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("warp bake pipeline layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("warp bake pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: WARP_LUT_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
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
    });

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
