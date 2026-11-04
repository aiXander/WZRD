//! A layer's bake (shader-memory P1–P3): `fn prepare(uv)`, a pure function of the
//! wall, rendered once per (shader, box + target shape, surface version) into a mipped
//! `Rgba16Float` texture the layer's `effect()` reads with `sample_prepared`.
//!
//! - **P1, pure.** [`impurities`] walks naga's call graph from `prepare` on the body's
//!   one parse: a dial, a clip, the memory, the slots, the clock or the audio is a load
//!   error naming it (`effects::check_prepare`).
//! - **P2, never hitch the wall.** One render thread draws both legs, so a bake runs
//!   as **one tile per frame** across all bakes ([`Bakes::encode_step`]): a band of
//!   rows rendered into a scratch texture of its own size and copied in. Tiles are
//!   sized on time, not on a cost per pixel: each timed tile (timestamp queries,
//!   read back a few frames later) scales the next by [`TILE_TARGET_MS`] / its time,
//!   between ¼× and 4×, never past what the probe's price allows in [`TILE_CAP_MS`].
//!   Why on time: a heavy per-pixel loop is latency-bound, a one-row tile takes about
//!   as long as thirty, so a per-pixel estimate from small tiles kept them small
//!   (measured: 766 one-row tiles for a bake the GPU does in ~80 ms). The mips follow
//!   the last tile. A bake whose total would pass [`REFUSE_MS`] is refused ("a bake this
//!   heavy belongs offline"): on the probe's price, or, without one, once a tile big
//!   enough to fill the GPU has been timed.
//! - **P3, one bake per key, shared, dropped when unused.** Plans hold their bakes as
//!   `Arc<Bake>` and the cache only a `Weak`: design, live, a retiring plan, a feed, a
//!   plan built and not yet swapped in all keep theirs alive by holding it, so no walk
//!   over "the plans" can miss one, and the last plan to let go frees the texture. A
//!   shader edit makes a new key (live coding makes a bake per edit), and the plan that
//!   replaces the old one holds the old bake only until the new one has landed
//!   (`compositor.rs`, swap on completion).
//!
//! The cache lives beside the surface bundle, on the `GpuContext`, not in a leg.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use crate::gpu::{FrameStateGpu, GpuContext, LayerParamsGpu, PassTextures, RegionIdentity, PREPARED_FORMAT};

/// What one tile aims at, in GPU ms: under the cap by a margin for a cost that varies
/// across the wall and a GPU clock that swings 3× at 60 Hz (a tile timed at a high
/// clock and run at a low one).
pub const TILE_TARGET_MS: f64 = 1.0;
/// P2: no frame spends more than this on a bake (by the estimate it was sized with).
pub const TILE_CAP_MS: f64 = 2.0;
/// P2: a bake whose total GPU time would pass this is refused.
pub const REFUSE_MS: f64 = 1000.0;
/// The first tile of a bake with no known cost, in pixels (one row at least): even a
/// refused-heavy shader (1 s per megapixel) costs ~1 ms here.
const FIRST_TILE_PX: u64 = 1024;
/// The smallest tile: about what fills the GPU. Under it a tile costs the same time
/// (a shader with a long serial loop per pixel timed 1 px and 2752 px both at ~1.3 ms:
/// the latency of one pixel's work), so shrinking further only stalls the bake. A
/// shader whose 1024 px pass the cap by throughput is over the 1 s limit anyway.
const MIN_TILE_PX: u64 = 1024;
/// Tile growth per tile, at most: a wrong estimate costs one small tile.
const GROWTH: u64 = 4;
/// Growth from a timed tile, at most: a fast reading (the clock up) can't overshoot
/// far when the clock drops again.
const TIMED_GROWTH: f64 = 2.0;
/// A runtime refusal (no probe price) waits for a timed tile this big: smaller ones
/// don't fill the GPU, so their time per pixel overstates the cost.
const THROUGHPUT_PX: u64 = 65_536;
/// Timestamp slots in flight (a tile's time reads back 2–3 frames later).
const TIMING_SLOTS: usize = 4;


// ── P1: the purity check ─────────────────────────────────────────────────────────

/// Prelude functions a bake may not call: they read what changes (dials, clips,
/// memory, slots, its own bake).
const FORBIDDEN_FNS: &[&str] = &[
    "f_param",
    "c_param",
    "i_param",
    "sample_image",
    "sample_feedback",
    "feedback_age",
    "load_feedback",
    "feedback_texel",
    "slot",
    "slots_age",
    "sample_prepared",
];

/// Textures a bake may not touch directly.
const FORBIDDEN_TEXTURES: &[&str] = &["image_tex", "image_from_tex", "feedback_tex", "prepared_tex", "slots_tex"];

/// `state` fields a bake may read: the canvas size and the surface's own state
/// (`surface_albedo` reads the wall dials, `conditioning_bound` the present bits),
/// which are part of the bake's key. Anything else (time, phases, bpm, audio, `dt`,
/// fields added later) is refused.
const STATE_ALLOWED: &[&str] = &["resolution", "depth_bound", "surface_flags", "wall"];
/// `layer` fields a bake may read: the target's identity and geometry, its distance
/// field and box. Dials, images, fades, the operator's fader and `@wall`, the memory
/// and slots meta are refused.
const LAYER_ALLOWED: &[&str] = &[
    "slice",
    "effect_id",
    "region_index",
    "region_count",
    "region_seed",
    "centroid_uv",
    "bbox_uv",
    "sdf",
    "layer_box",
];

/// What `fn prepare` reaches that a pure function of the wall may not, in the order
/// first met (empty = pure). Walks naga's call graph from `prepare`: a forbidden
/// prelude function is named and not descended into; in every other reached function
/// a forbidden texture, `state.<field>` or `layer.<field>` is named.
pub fn impurities(module: &naga::Module) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let Some((root, _)) = module.functions.iter().find(|(_, f)| f.name.as_deref() == Some("prepare")) else {
        return out;
    };
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root];
    let push = |out: &mut Vec<String>, what: String| {
        if !out.contains(&what) {
            out.push(what);
        }
    };
    while let Some(h) = stack.pop() {
        if !seen.insert(h) {
            continue;
        }
        let func = &module.functions[h];
        for (_, expr) in func.expressions.iter() {
            match *expr {
                naga::Expression::GlobalVariable(g) => {
                    if let Some(name) = module.global_variables[g].name.as_deref() {
                        if FORBIDDEN_TEXTURES.contains(&name) {
                            push(&mut out, name.to_string());
                        }
                    }
                }
                naga::Expression::AccessIndex { base, index } => {
                    if let naga::Expression::GlobalVariable(g) = func.expressions[base] {
                        let var = &module.global_variables[g];
                        let allowed = match var.name.as_deref() {
                            Some("state") => STATE_ALLOWED,
                            Some("layer") => LAYER_ALLOWED,
                            _ => continue,
                        };
                        let field = member_name(module, var.ty, index);
                        if !allowed.contains(&field.as_str()) {
                            push(&mut out, format!("{}.{field}", var.name.as_deref().unwrap_or("?")));
                        }
                    }
                }
                naga::Expression::Load { pointer } => {
                    // The whole uniform copied at once reads every field.
                    if let naga::Expression::GlobalVariable(g) = func.expressions[pointer] {
                        if let Some(name @ ("state" | "layer")) = module.global_variables[g].name.as_deref() {
                            push(&mut out, name.to_string());
                        }
                    }
                }
                _ => {}
            }
        }
        let mut calls = Vec::new();
        collect_calls(&func.body, &mut calls);
        for c in calls {
            match module.functions[c].name.as_deref() {
                Some(name) if FORBIDDEN_FNS.contains(&name) => push(&mut out, name.to_string()),
                _ => stack.push(c),
            }
        }
    }
    out
}

fn member_name(module: &naga::Module, ty: naga::Handle<naga::Type>, index: u32) -> String {
    match &module.types[ty].inner {
        naga::TypeInner::Struct { members, .. } => {
            members.get(index as usize).and_then(|m| m.name.clone()).unwrap_or_else(|| format!("#{index}"))
        }
        _ => format!("#{index}"),
    }
}

fn collect_calls(block: &naga::Block, out: &mut Vec<naga::Handle<naga::Function>>) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Call { function, .. } => out.push(*function),
            naga::Statement::Block(b) => collect_calls(b, out),
            naga::Statement::If { accept, reject, .. } => {
                collect_calls(accept, out);
                collect_calls(reject, out);
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_calls(&case.body, out);
                }
            }
            naga::Statement::Loop { body, continuing, .. } => {
                collect_calls(body, out);
                collect_calls(continuing, out);
            }
            _ => {}
        }
    }
}

/// P2's next tile, in pixels. Timed: the last timed tile's pixels × [`TILE_TARGET_MS`]
/// / its ms, between ¼× and [`TIMED_GROWTH`]×. Not yet timed (or no timestamp
/// queries): the target at the probe's price, at most `GROWTH`× [`FIRST_TILE_PX`], else
/// `FIRST_TILE_PX`. Never more than the probe's price allows in [`TILE_CAP_MS`], never
/// under [`MIN_TILE_PX`].
fn tile_px(prior: Option<f64>, last_timed: Option<(u64, f64)>) -> u64 {
    let prior = prior.filter(|ns| *ns > 0.0);
    let px = match (last_timed, prior) {
        (Some((px, ms)), _) => (px as f64 * (TILE_TARGET_MS / ms.max(1e-3)).clamp(0.25, TIMED_GROWTH)) as u64,
        (None, Some(ns)) => ((TILE_TARGET_MS * 1e6 / ns) as u64).min(FIRST_TILE_PX * GROWTH),
        (None, None) => FIRST_TILE_PX,
    };
    let cap = prior.map_or(u64::MAX, |ns| (TILE_CAP_MS * 1e6 / ns) as u64);
    px.min(cap).max(MIN_TILE_PX)
}

/// The next tile `[x0, y0, x1, y1]` of a `w × h` box, `px` pixels from row `next`,
/// column `col`. Under ⅔ of a row (a shader whose row alone would pass the target), or
/// a row left part-done: a span of that one row. Else whole rows (a row of up to 1.5×
/// the pixels when its measured cost stays under the cap: a 1024-px span of a 1376-px
/// row would leave a 352-px one, two tiles where one does), the nearest whole
/// count (flooring would round a slow growth away), never a row past [`TILE_CAP_MS`]
/// at the last tile's measured cost per row (`row_ms`), never past the box.
fn tile_rect(px: u64, row_ms: Option<f64>, (next, col): (u32, u32), (w, h): (u32, u32)) -> [u32; 4] {
    let w = w.max(1);
    let row_fits = row_ms.is_none_or(|ms| ms <= TILE_CAP_MS);
    if col > 0 || px < w as u64 && !(px * 3 >= w as u64 * 2 && row_fits) {
        let span = (px.min(u32::MAX as u64) as u32).clamp(1, w - col.min(w - 1));
        let col = col.min(w - 1);
        return [col, next, col + span, next + 1];
    }
    let mut rows = ((px as f64 / w as f64).round().min(u32::MAX as f64)) as u32;
    if let Some(ms) = row_ms.filter(|ms| *ms > 0.0) {
        rows = rows.min((TILE_CAP_MS / ms) as u32);
    }
    let rows = rows.clamp(1, h.saturating_sub(next).max(1));
    [0, next, w, next + rows]
}

/// Where the bake stands once tile `[x0, y0, x1, y1]` of a `w × h` box has run.
fn after_tile([_, y0, x1, y1]: [u32; 4], (w, h): (u32, u32)) -> Stage {
    let (next, col) = if x1 >= w { (y1, 0) } else { (y0, x1) };
    if next >= h { Stage::Mips } else { Stage::Tiles { next, col } }
}

// ── P3: the key ──────────────────────────────────────────────────────────────────

/// One bake per key (P3): the shader text (its pipeline key is content-derived), the
/// layer's box + target shape (and whether it is the canvas: another identity), the
/// pack, and the surface version (the bundle bake, the conditioning set, the wall
/// dials: [`GpuContext::bake_surface_version`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BakeKey {
    pub pipeline_key: String,
    /// The box in canvas pixels `[x0, y0, x1, y1]` (`memory::memory_rect`) and the canvas.
    pub rect: [u32; 4],
    pub canvas: (u32, u32),
    /// The target's sorted region slices: what `region_sdf` measures in `prepare`.
    pub shape: Vec<u32>,
    pub whole_canvas: bool,
    pub pack: PathBuf,
    pub surface: u64,
}

impl BakeKey {
    fn size(&self) -> (u32, u32) {
        ((self.rect[2] - self.rect[0]).max(1), (self.rect[3] - self.rect[1]).max(1))
    }

    fn px(&self) -> u64 {
        let (w, h) = self.size();
        w as u64 * h as u64
    }

    /// The box in canvas uv: `LayerParams.layer_box`.
    pub fn box_uv(&self) -> [f32; 4] {
        crate::memory::rect_uv(self.rect, self.canvas)
    }
}

// ── a bake ───────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Stage {
    /// Rows `next..` still to render, row `next` from column `col` on.
    Tiles { next: u32, col: u32 },
    /// Every tile has landed; the mips go next.
    Mips,
    Done,
    Refused(String),
}

struct Progress {
    stage: Stage,
    /// The last tile's pixels (growth limit).
    last_px: u64,
    /// This bake's latest timed tile `(pixels, ms)`: what sizes the next one.
    last_timed: Option<(u64, f64)>,
    /// The best (lowest) ns per pixel of its timed tiles big enough to fill the GPU
    /// ([`THROUGHPUT_PX`]): what a runtime refusal reads (noise only adds time).
    best: Option<f64>,
    samples: u32,
    /// Measured GPU ms over the tiles timed so far, and tiles run.
    spent_ms: f64,
    tiles: u32,
}

/// One bake: its texture, the pipeline that renders it (held, so the pipeline GC can't
/// drop it mid-bake) and its progress. Shared by every plan whose layer has its key.
pub struct Bake {
    key: BakeKey,
    label: String,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    pipeline: wgpu::RenderPipeline,
    identity: RegionIdentity,
    /// FrameState at 0, LayerParams at `stride`.
    uniforms: wgpu::Buffer,
    stride: u64,
    /// The cost to size tiles with before this bake has its own (probe, or a finished
    /// bake of the same shader): ns per pixel.
    prior: Option<f64>,
    progress: Mutex<Progress>,
    /// The last tile's scratch texture, reused while tiles keep their size.
    scratch: Mutex<Option<wgpu::Texture>>,
}

impl std::fmt::Debug for Bake {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bake").field("label", &self.label).field("key", &self.key).finish()
    }
}

impl Bake {
    fn progress(&self) -> MutexGuard<'_, Progress> {
        self.progress.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn key(&self) -> &BakeKey {
        &self.key
    }

    /// The whole mip chain, for binding 9.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline
    }

    pub fn identity(&self) -> RegionIdentity {
        self.identity
    }

    pub fn is_done(&self) -> bool {
        self.progress().stage == Stage::Done
    }

    /// Why it was refused (P2: over [`REFUSE_MS`]).
    pub fn refused(&self) -> Option<String> {
        match &self.progress().stage {
            Stage::Refused(why) => Some(why.clone()),
            _ => None,
        }
    }

    /// Tiles run so far.
    pub fn tiles(&self) -> u32 {
        self.progress().tiles
    }

    pub fn gpu_bytes(&self) -> u64 {
        crate::perf::texture_bytes(&self.texture)
    }

    /// What a refusal prices the bake at, ns per pixel: the probe's, else its own best
    /// throughput-sized tile.
    fn cost(&self, p: &Progress) -> Option<f64> {
        self.prior.or(p.best)
    }

    /// The next tile from row `next`, column `col`.
    fn next_tile(&self, p: &Progress, at: (u32, u32)) -> [u32; 4] {
        let (w, _) = self.key.size();
        let row_ms = p.last_timed.map(|(px, ms)| ms * w as f64 / px.max(1) as f64);
        tile_rect(tile_px(self.prior, p.last_timed), row_ms, at, self.key.size())
    }

    /// One timed tile into the record.
    fn record(p: &mut Progress, px: u64, ms: f64) {
        p.last_timed = Some((px, ms));
        p.samples += 1;
        if px >= THROUGHPUT_PX {
            let ns = ms * 1e6 / px as f64;
            p.best = Some(p.best.map_or(ns, |m| m.min(ns)));
        }
    }

    /// A tile's measured GPU time. Refuses the bake once its projected total passes
    /// [`REFUSE_MS`] (see [`Self::cost`]).
    fn note_tile(&self, px: u64, ms: f64) {
        let mut p = self.progress();
        p.spent_ms += ms;
        if px == 0 || !ms.is_finite() {
            return;
        }
        Self::record(&mut p, px, ms);
        self.refuse_if_heavy(&mut p);
    }

    /// A timed tile, as the tile timer reports one (tests).
    #[cfg(test)]
    pub(crate) fn note_tile_ms(&self, px: u64, ms: f64) {
        self.note_tile(px, ms);
    }

    fn refuse_if_heavy(&self, p: &mut Progress) {
        let Some(ns) = self.cost(p) else { return };
        let total_ms = ns * self.key.px() as f64 / 1e6;
        if total_ms > REFUSE_MS && !matches!(p.stage, Stage::Done | Stage::Refused(_)) {
            let why = format!(
                "{}: `fn prepare` would take ≈ {:.0} ms of GPU over its {}×{} box, past the {:.0} ms limit: \
                 a bake this heavy belongs offline (bake it into a conditioning map, or make prepare cheaper)",
                self.label,
                total_ms,
                self.key.size().0,
                self.key.size().1,
                REFUSE_MS
            );
            log::warn!("bake refused: {why}");
            p.stage = Stage::Refused(why);
        }
    }

    /// Write this bake's uniforms (the surface as it is now) and its tile bind group.
    /// `layer_box` is the tile's own part of the box, so `fs_prepare` maps the tile's
    /// scratch texture onto exactly those canvas uvs.
    fn bind(&self, gpu: &GpuContext, [tx0, ty0, tx1, ty1]: [u32; 4]) -> wgpu::BindGroup {
        let (cw, ch) = self.key.canvas;
        let frame = FrameStateGpu::zeroed(cw, ch).with_surface(gpu);
        let mut layer = LayerParamsGpu::build(0, 0, &self.identity, &[], &[]);
        layer.sdf = gpu.surface.sdf_params(&self.key.shape);
        let [bx0, by0, bx1, by1] = self.key.box_uv();
        let (w, h) = self.key.size();
        let (w, h) = (w as f32, h as f32);
        layer.layer_box = [
            bx0 + (bx1 - bx0) * tx0 as f32 / w,
            by0 + (by1 - by0) * ty0 as f32 / h,
            bx0 + (bx1 - bx0) * tx1 as f32 / w,
            by0 + (by1 - by0) * ty1 as f32 / h,
        ];
        gpu.queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&frame));
        gpu.queue.write_buffer(&self.uniforms, self.stride, bytemuck::bytes_of(&layer));
        crate::gpu::canvas_bind_group(
            gpu,
            &format!("bake bg [{}]", self.label),
            wgpu::BufferBinding {
                buffer: &self.uniforms,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<FrameStateGpu>() as u64),
            },
            wgpu::BufferBinding {
                buffer: &self.uniforms,
                offset: self.stride,
                size: wgpu::BufferSize::new(std::mem::size_of::<LayerParamsGpu>() as u64),
            },
            None,
            None,
            PassTextures::default(),
        )
    }

    fn level_view(&self, level: u32) -> wgpu::TextureView {
        self.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("bake level"),
            base_mip_level: level,
            mip_level_count: Some(1),
            ..Default::default()
        })
    }

    /// Render tile `[x0, y0, x1, y1]` of level 0: into a scratch texture (grown to the
    /// largest tile so far, the tile in its corner), then copied in. A pass over the bake itself would load and store the whole texture
    /// (a tile-based GPU moves its attachment whole), a fixed cost that swamped small
    /// tiles (measured: a one-row tile of a 1376×768 box timed 1.1 ms, mostly that).
    fn encode_tile(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        rect: [u32; 4],
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let [x0, y0, x1, y1] = rect;
        let (tw, th) = (x1 - x0, y1 - y0);
        let bind_group = self.bind(gpu, rect);
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if scratch.as_ref().is_none_or(|t| t.width() < tw || t.height() < th) {
            let (sw, sh) = scratch.as_ref().map_or((tw, th), |t| (t.width().max(tw), t.height().max(th)));
            *scratch = Some(gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("bake tile scratch"),
                size: wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: PREPARED_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }));
        }
        let tile = scratch.as_ref().expect("made above");
        let view = tile.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bake tile"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_viewport(0.0, 0.0, tw as f32, th as f32, 0.0, 1.0);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_texture(
            tile.as_image_copy(),
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: x0, y: y0, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
        );
    }
}

// ── the cache ────────────────────────────────────────────────────────────────────

/// The mip pass: the surface bundle's binomial halving, level by level.
struct Mips {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
}

impl Mips {
    fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bake mips layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bake mips shader"),
            source: wgpu::ShaderSource::Wgsl(crate::gpu::compose_output_shader(crate::gpu::PREPARE_MIPS_WGSL).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bake mips pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bake mips pipeline"),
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
                targets: &[Some(wgpu::ColorTargetState { format: PREPARED_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, layout }
    }

    fn encode(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, bake: &Bake) {
        for level in 1..bake.texture.mip_level_count() {
            let src = bake.level_view(level - 1);
            let dst = bake.level_view(level);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bake mips bg"),
                layout: &self.layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src) }],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bake mip"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

const MAP_IDLE: u8 = 0;
const MAP_PENDING: u8 = 1;
const MAP_OK: u8 = 2;
const MAP_ERR: u8 = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Free,
    /// Written by this frame's tile; its map goes out after the submit.
    Encoded,
    Mapping,
}

struct TimingSlot {
    set: wgpu::QuerySet,
    readback: wgpu::Buffer,
    state: SlotState,
    map: Arc<AtomicU8>,
    /// The tile it timed.
    bake: Weak<Bake>,
    px: u64,
}

/// One render pass, submitted and waited on, and its GPU time in ms when the adapter
/// has timestamp queries (else `None`: the caller falls back to the wall clock). The
/// probe prices a `prepare` with it: a wall clock over a small tile reads mostly the
/// submit and the GPU waking up, which swung one shader's price 60 ms ↔ 2.4 s.
pub(crate) fn timed_pass_blocking(
    gpu: &GpuContext,
    label: &str,
    encode: impl FnOnce(&mut wgpu::CommandEncoder, Option<wgpu::RenderPassTimestampWrites<'_>>),
) -> Option<f64> {
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    if !gpu.timestamps_supported {
        encode(&mut encoder, None);
        gpu.queue.submit([encoder.finish()]);
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        return None;
    }
    let set = gpu.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some(label), ty: wgpu::QueryType::Timestamp, count: 2 });
    let buffer = |usage, label| gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 16, usage, mapped_at_creation: false });
    let resolve = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, "timed pass resolve");
    let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, "timed pass readback");
    encode(
        &mut encoder,
        Some(wgpu::RenderPassTimestampWrites { query_set: &set, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1) }),
    );
    encoder.resolve_query_set(&set, 0..2, &resolve, 0);
    encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 16);
    gpu.queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let ticks = {
        let data = readback.slice(..).get_mapped_range().ok()?;
        let t = |k: usize| u64::from_le_bytes(data[k * 8..k * 8 + 8].try_into().expect("8 bytes"));
        t(1).saturating_sub(t(0))
    };
    readback.unmap();
    let ms = ticks as f64 * gpu.queue.get_timestamp_period() as f64 / 1e6;
    (ms > 0.0 && ms < 10_000.0).then_some(ms)
}

/// The bakes' own tile timer (P2): every tile the perf monitor isn't sampling gets a
/// begin/end timestamp pair, read back a few frames later without blocking.
struct TileTimer {
    slots: Vec<TimingSlot>,
    resolve: wgpu::Buffer,
    period_ns: f64,
}

impl TileTimer {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let stride = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
        let slots = (0..TIMING_SLOTS)
            .map(|i| TimingSlot {
                set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some(&format!("bake tile timestamps {i}")),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("bake tile timestamp readback {i}")),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: SlotState::Free,
                map: Arc::new(AtomicU8::new(MAP_IDLE)),
                bake: Weak::new(),
                px: 0,
            })
            .collect();
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake tile timestamp resolve"),
            size: stride * TIMING_SLOTS as u64,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self { slots, resolve, period_ns: queue.get_timestamp_period() as f64 }
    }

    /// Hand finished readbacks to their bakes.
    fn collect(&mut self) {
        for slot in &mut self.slots {
            if slot.state != SlotState::Mapping {
                continue;
            }
            match slot.map.load(Ordering::Acquire) {
                MAP_OK => {
                    let ticks = {
                        let data = slot.readback.slice(..).get_mapped_range().expect("buffer is mapped");
                        let t = |k: usize| u64::from_le_bytes(data[k * 8..k * 8 + 8].try_into().expect("8 bytes"));
                        t(1).saturating_sub(t(0))
                    };
                    slot.readback.unmap();
                    let ms = ticks as f64 * self.period_ns / 1e6;
                    // An unwritten or wrapped pair isn't a measurement.
                    if ms > 0.0 && ms < 10_000.0 {
                        if let Some(bake) = slot.bake.upgrade() {
                            bake.note_tile(slot.px, ms);
                        }
                    }
                    slot.state = SlotState::Free;
                }
                MAP_ERR => slot.state = SlotState::Free,
                _ => {}
            }
        }
    }

    fn free_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| s.state == SlotState::Free)
    }

    /// After the submit that carried the tile: start its readback.
    fn after_submit(&mut self) {
        for slot in &mut self.slots {
            if slot.state != SlotState::Encoded {
                continue;
            }
            slot.state = SlotState::Mapping;
            slot.map.store(MAP_PENDING, Ordering::Relaxed);
            let cb = Arc::clone(&slot.map);
            slot.readback.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                cb.store(if res.is_ok() { MAP_OK } else { MAP_ERR }, Ordering::Release);
            });
        }
    }
}

struct Inner {
    /// Every bake some plan may still hold, oldest first (the order tiles run in).
    bakes: Vec<Weak<Bake>>,
    /// ns per pixel by pipeline key: the probe's, or a finished bake's own best.
    costs: HashMap<String, f64>,
    timer: Option<TileTimer>,
}

/// The engine's bakes (P3), once per process on the `GpuContext`.
pub struct Bakes {
    inner: Mutex<Inner>,
    mips: Mips,
    stride: u64,
}

impl Bakes {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, timestamps: bool) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(16) as u64;
        let stride = (std::mem::size_of::<FrameStateGpu>() as u64).div_ceil(align) * align;
        Self {
            inner: Mutex::new(Inner {
                bakes: Vec::new(),
                costs: HashMap::new(),
                timer: timestamps.then(|| TileTimer::new(device, queue)),
            }),
            mips: Mips::new(device),
            stride,
        }
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The bake for `key`: the one some plan already holds, else a new one, queued.
    /// `pipeline` is the effect's `fs_prepare` pipeline.
    pub fn get_or_make(
        &self,
        gpu: &GpuContext,
        key: BakeKey,
        pipeline: &wgpu::RenderPipeline,
        identity: RegionIdentity,
        label: &str,
    ) -> Arc<Bake> {
        let mut inner = self.inner();
        inner.bakes.retain(|w| w.strong_count() > 0);
        if let Some(b) = inner.bakes.iter().filter_map(Weak::upgrade).find(|b| b.key == key) {
            return b;
        }
        let (w, h) = key.size();
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("bake [{label}]")),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: crate::surface::mip_count(w, h),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PREPARED_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let uniforms = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("bake uniforms [{label}]")),
            size: self.stride + std::mem::size_of::<LayerParamsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prior = inner.costs.get(&key.pipeline_key).copied();
        let bake = Arc::new(Bake {
            label: label.to_string(),
            texture,
            view,
            pipeline: pipeline.clone(),
            identity,
            uniforms,
            stride: self.stride,
            prior,
            progress: Mutex::new(Progress {
                stage: Stage::Tiles { next: 0, col: 0 },
                last_px: 0,
                last_timed: None,
                best: None,
                samples: 0,
                spent_ms: 0.0,
                tiles: 0,
            }),
            scratch: Mutex::new(None),
            key,
        });
        // A cost already known prices the whole bake before a tile runs.
        bake.refuse_if_heavy(&mut bake.progress());
        inner.bakes.push(Arc::downgrade(&bake));
        bake
    }

    /// The probe measured a shader's `prepare` (ns per pixel at full resolution).
    pub fn note_cost(&self, pipeline_key: &str, ns_per_px: f64) {
        self.inner().costs.insert(pipeline_key.to_string(), ns_per_px);
    }

    /// Bakes some plan still holds.
    pub fn alive(&self) -> usize {
        self.inner().bakes.iter().filter(|w| w.strong_count() > 0).count()
    }

    /// Bytes of every bake some plan still holds (perf `gpu_mb`).
    pub fn gpu_bytes(&self) -> u64 {
        let inner = self.inner();
        let timer = inner.timer.as_ref().map_or(0, |t| t.resolve.size() + 16 * t.slots.len() as u64);
        timer + inner.bakes.iter().filter_map(Weak::upgrade).map(|b| b.gpu_bytes() + b.uniforms.size()).sum::<u64>()
    }

    /// The oldest bake still held and not finished.
    fn next_bake(inner: &mut Inner) -> Option<Arc<Bake>> {
        inner.bakes.retain(|w| w.strong_count() > 0);
        inner
            .bakes
            .iter()
            .filter_map(Weak::upgrade)
            .find(|b| matches!(b.progress().stage, Stage::Tiles { .. } | Stage::Mips))
    }

    /// P2, once per frame, early in the frame's encoder: one tile of the oldest
    /// unfinished bake (or its mips, after its last tile). Nothing while the surface is
    /// still loading: a bake reads the wall, and one keyed on a half-loaded surface
    /// would be thrown away when it lands. The tile is timed by the perf monitor when
    /// it samples this frame (`GpuPass::Prepare`), else by the bakes' own timer.
    pub fn encode_step(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        perf_timer: &mut Option<crate::gpu_timing::GpuTimer>,
    ) {
        let mut inner = self.inner();
        if let Some(t) = inner.timer.as_mut() {
            t.collect();
        }
        if !gpu.surface.settled() {
            return;
        }
        let Some(bake) = Self::next_bake(&mut inner) else { return };
        let stage = bake.progress().stage.clone();
        match stage {
            Stage::Tiles { next, col } => {
                let rect = bake.next_tile(&bake.progress(), (next, col));

                let px = (rect[2] - rect[0]) as u64 * (rect[3] - rect[1]) as u64;
                let sampled = perf_timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Prepare));
                let own = match (&sampled, inner.timer.as_ref().and_then(|t| t.free_slot())) {
                    (None, Some(k)) => Some(k),
                    _ => None,
                };
                let writes = sampled.or_else(|| {
                    own.map(|k| wgpu::RenderPassTimestampWrites {
                        query_set: &inner.timer.as_ref().expect("free slot").slots[k].set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    })
                });
                bake.encode_tile(gpu, encoder, rect, writes);
                if let (Some(k), Some(timer)) = (own, inner.timer.as_mut()) {
                    let at = k as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
                    encoder.resolve_query_set(&timer.slots[k].set, 0..2, &timer.resolve, at);
                    encoder.copy_buffer_to_buffer(&timer.resolve, at, &timer.slots[k].readback, 0, 16);
                    let slot = &mut timer.slots[k];
                    slot.state = SlotState::Encoded;
                    slot.bake = Arc::downgrade(&bake);
                    slot.px = px;
                }
                let mut p = bake.progress();
                p.last_px = px;
                p.tiles += 1;
                if matches!(p.stage, Stage::Tiles { .. }) {
                    p.stage = after_tile(rect, bake.key.size());
                }
            }
            Stage::Mips => {
                self.mips.encode(&gpu.device, encoder, &bake);
                let mut p = bake.progress();
                if p.stage == Stage::Mips {
                    p.stage = Stage::Done;
                    *bake.scratch.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    // The next bake of this shader (a surface change) starts at its size.
                    if let Some(ns) = p.best {
                        inner.costs.insert(bake.key.pipeline_key.clone(), ns);
                    }
                    log::info!("bake {} landed: {} tile(s), {:.1} ms GPU measured", bake.label, p.tiles, p.spent_ms);
                }
            }
            Stage::Done | Stage::Refused(_) => {}
        }
    }

    /// After the submit that carried [`Self::encode_step`]'s tile: start its readback.
    pub fn after_submit(&self) {
        if let Some(t) = self.inner().timer.as_mut() {
            t.after_submit();
        }
    }

    /// Offscreen tools and tests (`--still`, plans built by hand): run every held bake
    /// to the end now, blocking, each as a few large tiles timed on the wall clock, so
    /// a too-heavy one is still refused (after its first tile). Returns the refusals.
    pub fn finish(&self, gpu: &GpuContext) -> Vec<String> {
        let mut refused = Vec::new();
        loop {
            let bake = {
                let mut inner = self.inner();
                Self::next_bake(&mut inner)
            };
            let Some(bake) = bake else { break };
            let stage = bake.progress().stage.clone();
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bake (finish)") });
            match stage {
                Stage::Tiles { next, col } => {
                    let (w, h) = bake.key.size();
                    // A sliver first to price it, then the rest in one go (or refused); a
                    // row left part-done by the frame loop is finished first.
                    let rect = if col > 0 {
                        [col, next, w, next + 1]
                    } else if next == 0 {
                        [0, 0, w, (h / 16).max(1)]
                    } else {
                        [0, next, w, h]
                    };
                    bake.encode_tile(gpu, &mut encoder, rect, None);
                    let started = std::time::Instant::now();
                    gpu.queue.submit([encoder.finish()]);
                    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
                    let ms = started.elapsed().as_secs_f64() * 1000.0;
                    {
                        let mut p = bake.progress();
                        p.tiles += 1;
                        p.last_px = (rect[2] - rect[0]) as u64 * (rect[3] - rect[1]) as u64;
                        if matches!(p.stage, Stage::Tiles { .. }) {
                            p.stage = after_tile(rect, (w, h));
                        }
                    }
                    // Wall-clock, so one sample is enough to refuse in a tool.
                    let mut p = bake.progress();
                    // Wall clock over a sliver of the box: it fills the GPU on any real box,
                    // so it counts as a throughput tile here.
                    let px = (rect[2] - rect[0]) as u64 * (rect[3] - rect[1]) as u64;
                    Bake::record(&mut p, px.max(THROUGHPUT_PX), ms * px.max(THROUGHPUT_PX) as f64 / px as f64);
                    p.spent_ms += ms;
                    bake.refuse_if_heavy(&mut p);
                    if let Stage::Refused(why) = &p.stage {
                        refused.push(why.clone());
                    }
                }
                Stage::Mips => {
                    self.mips.encode(&gpu.device, &mut encoder, &bake);
                    gpu.queue.submit([encoder.finish()]);
                    bake.progress().stage = Stage::Done;
                }
                Stage::Done | Stage::Refused(_) => {}
            }
        }
        refused
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn impure(body: &str) -> Vec<String> {
        let parsed = crate::gpu::parse_effect(body).unwrap_or_else(|(e, src)| panic!("{}", e.emit_to_string(&src)));
        impurities(&parsed.module)
    }

    const EFFECT: &str = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return sample_prepared(uv, 0.0) * mask; }";

    /// P1: the surface readers, region distance, identity and the canvas size are the
    /// wall; a dial, a clip, the memory, the slots, the clock and the audio are not.
    #[test]
    fn prepare_may_read_the_wall_and_nothing_that_changes() {
        let pure = format!(
            "fn helper(uv: vec2<f32>) -> f32 {{ return region_sdf(uv) + region_seed() + state.resolution.x; }}\n\
             fn prepare(uv: vec2<f32>) -> vec4<f32> {{\n\
               let a = surface_albedo(uv, 0.01);\n\
               return vec4<f32>(a, conditioning(MAP_EDGES_CANNY, uv, 0.0).r + surface_flow(uv, 0.02).z + helper(uv));\n\
             }}\n{EFFECT}"
        );
        assert!(impure(&pure).is_empty(), "{:?}", impure(&pure));
        for (call, named) in [
            ("f32(f_param(0u))", "f_param"),
            ("c_param(1u).r", "c_param"),
            ("sample_image(uv).r", "sample_image"),
            ("state.time", "state.time"),
            ("state.audio_low", "state.audio_low"),
            ("state.dt", "state.dt"),
            ("layer.opacity", "layer.opacity"),
            ("textureSampleLevel(image_tex, image_sampler, uv, 0.0).r", "image_tex"),
        ] {
            // Through a helper too: the walk follows calls.
            let body = format!(
                "fn helper(uv: vec2<f32>) -> f32 {{ return {call}; }}\n\
                 fn prepare(uv: vec2<f32>) -> vec4<f32> {{ return vec4<f32>(helper(uv)); }}\n{EFFECT}"
            );
            assert_eq!(impure(&body), vec![named.to_string()], "{call}");
        }
    }

    /// P2's tile sizing, on time: a first tile of ~1024 px (or the probe's price, at
    /// most 4096 px); then each timed tile scales the next by target / its ms, ¼×..4×,
    /// never past the probe's price for the cap; rows never past the box.
    #[test]
    fn tiles_follow_their_measured_time() {
        assert_eq!(tile_px(None, None), 1024);
        assert_eq!(tile_px(Some(500.0), None), 2000, "0.5 µs/px: the target is 2000 px");
        assert_eq!(tile_px(Some(0.0), None), 1024, "a probe reading it free proves nothing");
        assert_eq!(tile_px(Some(1.0), None), 4096, "a cheap shader still starts small");
        // A latency-bound tile: one row took the target already → it stays; under it grows.
        assert_eq!(tile_px(None, Some((1376, 1.0))), 1376);
        assert_eq!(tile_px(None, Some((1376, 0.1))), 1376 * 2, "at most 2× a step");
        assert_eq!(tile_px(None, Some((40_000, 20.0))), 10_000, "at least ¼× a step");
        assert_eq!(tile_px(Some(100.0), Some((1376, 0.1))), 2752);
        assert_eq!(tile_px(Some(1000.0), Some((1000, 0.1))), 2000, "the probe's price caps a tile at 2 ms");
        // Latency-bound (every tile ~1.3 ms, one pixel or thousands): never under 1024 px.
        assert_eq!(tile_px(None, Some((1024, 1.4))), 1024);
        let wh = (1000, 1000);
        assert_eq!(tile_rect(1024, None, (0, 0), wh), [0, 0, 1000, 1]);
        assert_eq!(tile_rect(1600, Some(0.8), (0, 0), wh), [0, 0, 1000, 2], "the nearest whole row count");
        assert_eq!(tile_rect(1600, Some(1.2), (0, 0), wh), [0, 0, 1000, 1], "never a row past the cap");
        assert_eq!(tile_rect(10_000, None, (990, 0), wh), [0, 990, 1000, 1000], "never past the box");
        // A row too heavy for one tile: spans of it, then the next row.
        assert_eq!(tile_rect(400, Some(5.0), (7, 0), wh), [0, 7, 400, 8]);
        assert_eq!(tile_rect(700, Some(1.4), (7, 0), wh), [0, 7, 1000, 8], "⅔ of a row under the cap: the row");
        assert_eq!(tile_rect(700, Some(2.5), (7, 0), wh), [0, 7, 700, 8], "a row over the cap: a span");
        assert_eq!(tile_rect(400, Some(5.0), (7, 800), wh), [800, 7, 1000, 8], "never past the row");
        assert_eq!(after_tile([0, 7, 400, 8], wh), Stage::Tiles { next: 7, col: 400 });
        assert_eq!(after_tile([800, 7, 1000, 8], wh), Stage::Tiles { next: 8, col: 0 });
        assert_eq!(after_tile([0, 990, 1000, 1000], wh), Stage::Mips);
    }
}
