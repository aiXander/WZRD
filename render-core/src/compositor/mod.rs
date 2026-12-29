//! Compositor — turns a parsed scene + loaded pack into a linear pass plan
//! and executes it each frame (§3.6 "Internal compile step — pass plan").
//!
//! Per frame the render thread evaluates drivers, fills each drawing pass's slot
//! of the plan's one uniform buffer (one `write_buffer` per leg) and draws three
//! verts per pass. A layer's `stages` (roadmap §5.15) render offscreen first, each
//! into a canvas-sized texture the next one reads as its `image`
//! ([`PassPlan::encode_stages`]); only the layer's own effect reaches the composite.
//!
//! The types live here, with `tick`, the bind groups and the layer flags; the rest
//! by concern: `build` (scene → passes), `images` (C5 inputs, playheads, uploads,
//! `clip.energy`), `fades` (clip fades, retiring layers, feed take-over),
//! `shader_memory` (integrated dials, memory, slots, bakes), `encode` (stages,
//! ticks, updates, composite, thumbnail), `placement` (scissors and image boxes).

mod build;
mod encode;
mod fades;
mod images;
mod placement;
mod shader_memory;
#[cfg(test)]
pub(crate) mod tests;

pub use build::BuildExtras;
pub use shader_memory::BakeRefusal;
pub use images::{fresh_image_jobs, image_jobs_for, ClipClock, ImageOpens};
use build::*;
use images::*;
use placement::*;
use shader_memory::*;

use anyhow::{anyhow, Result};

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use crate::drivers::{ClipFadeSpec, FrameContext, Glide, ParamOverrides, PickRate, ScalarValue};
use crate::telemetry::DriverRow;
use crate::effects::{
    Bounds, LayerEffect, EffectDef, EffectKind, EffectRegistry, ImageDefault, ImageFit, ImageParam, ImagePlace, ImagePlacement, ImageRotate, MAX_MIRROR_BLEND,
    InlineEffectSpec, Integrate, IntegrateClock, MemoryShape, MAX_SCALAR_PARAMS,
};
use crate::gpu::{
    layer_bind_group, post_bind_group, white_mask_bind_group, FrameStateGpu, GpuContext, ImageEncoding, ImageRect, RegionIdentity, LayerParamsGpu,
    PassTextures,
    BUILTIN_PIPELINE_KEY, IMAGE_MIRROR_X, IMAGE_MIRROR_Y, IMAGE_READ_FLIP_X, IMAGE_READ_FLIP_Y, IMAGE_TRANSPOSE,
};
use crate::memory::{self, Memory, SharedMemory, SharedSlots, Slots};
use crate::prepare::{Bake, BakeKey};
use crate::video::{ClipWindow, ImageSource};
use crate::pack::LoadedPack;
use crate::scene::{resolve_selector, BlendMode, LayerSpec, EffectRef, PickMode, SceneFile};

/// A single pass to draw per frame. Owns its per-layer uniform buffer +
/// bind group; the pipeline lives in the gpu pipeline cache, keyed by
/// `pipeline_key`.
pub struct LayerPass {
    pub layer_id: String,
    pub pipeline_key: String,
    pub effect_id: u32,
    /// The atlas slice this pass draws from: the region's, or its group's
    /// edge-faded one ([`crate::feather`]). Follows bakes ([`PassPlan::feather_landed`]).
    pub slice: u32,
    /// The region this pass lights, and the group its layer targets: what
    /// `slice` is resolved from.
    region_slice: u32,
    group: Option<String>,
    /// A `canvas` layer's pass: the whole frame through the white mask, not its
    /// stand-in member's slice (feather bakes leave it alone).
    canvas: bool,
    /// The region's pack `z`: draw order among one layer's passes.
    pub z: i32,
    /// The run entry this pass belongs to: layers draw in scene (row) order, which
    /// a blend other than `add` makes visible.
    rank: usize,
    /// How the pass meets the composite under it (`add` for stages and master
    /// effects, which draw into cleared targets).
    pub blend: BlendMode,
    /// Resolved per-layer params. Re-evaluated each frame because some
    /// may be driver-bound (clock, audio).
    pub scalars: Vec<ScalarValue>,
    /// Declared names for `scalars`, parallel by index. Used by the
    /// `drivers` telemetry snapshot so the UI can label live values.
    pub scalar_names: Vec<String>,
    /// shader-memory D1: (scalar index, index into `PassPlan::integrators`) for each
    /// dial that declares `integrate`; empty for most effects.
    integrated: Vec<(usize, usize)>,
    pub colors: Vec<[f32; 4]>,
    /// How many mask slices this pass's parent layer resolved to (the
    /// "affects" count surfaced in the driver rack).
    pub sibling_count: u32,
    /// §5.2 per-region identity, baked into the uniform every tick.
    pub identity: RegionIdentity,
    /// Index into `PassPlan::picks` when the parent layer has a `pick`
    /// selector; `None` = always drawn.
    pub pick_group: Option<usize>,
    /// Whether this pass draws this frame. Always `true` for un-picked
    /// passes; toggled by the pick machinery in [`PassPlan::tick`].
    pub active: bool,
    /// Operator layer fader for this frame, folded from the `@opacity` /
    /// `@mute` / `@solo` overrides in [`PassPlan::tick`]. `0` skips the draw.
    pub opacity: f32,
    /// The `@bypass` override at 1, folded in [`PassPlan::tick`]: the pass hands its
    /// `image` on instead of running its effect, and its memory waits (like a mute).
    pub bypass: bool,
    /// The `@bypass` override below 1 (the operator's strength slider: strength =
    /// 1 − dry): the effect runs and `fs_main` mixes its input back in by this much.
    pub dry: f32,
    /// C5 image for this pass — index into `PassPlan::images`, placement
    /// rect (uv) and texel encoding — when its layer opened one; `None` =
    /// `sample_image` is transparent.
    pub image: Option<(usize, ImageRect, ImageEncoding)>,
    /// This pass's part in a clip fade on its layer.
    fade: Option<PassFade>,
    /// What `region_sdf` measures for this pass (sorted region slices): its region,
    /// or the layer's whole target for a merged layer, a canvas layer and a stage.
    sdf_shape: Vec<u32>,
    /// A chain stage: renders offscreen into this entry of `PassPlan::images`, one
    /// pass over its layer's whole box, never into the composite. These sort first
    /// in `layer_passes`, upstream first.
    stage: Option<usize>,
    /// Where the stage renders this frame, set in [`PassPlan::tick`]: its own output,
    /// or, when the stages after it are at strength 0, the picture their reader reads.
    /// `None` = no pass this frame (not a stage, no reader draws, or it is itself at
    /// strength 0 behind another stage, which then renders in its place).
    stage_out: Option<usize>,
    /// A master effect (the scene's `post`): runs after the composite, over the whole
    /// canvas, never into it. These sort last in `layer_passes`, first to last.
    post: Option<PostPass>,
    /// Pixel scissor `[x, y, w, h]` on the composite — the region's mask
    /// support, padded for the linear mask filter ([`region_scissor`]) —
    /// or `None` for a full-canvas pass (a [`Bounds::Canvas`] effect). A
    /// zero-area rect (all-zero mask) draws nothing.
    pub scissor: Option<[u32; 4]>,
    /// shader-memory K4: index into `PassPlan::memories` when the effect defines
    /// `fn update`, and this pass's draw in it, `[x, y, w, h]` in memory pixels
    /// (the region's box; the whole memory for a canvas, merged layer or stage).
    memory: Option<usize>,
    update_scissor: [u32; 4],
    /// shader-memory P1: index into `PassPlan::bakes` when the effect defines
    /// `fn prepare`. The pass doesn't draw until its layer's first bake has landed.
    bake: Option<usize>,
    /// The bind group reading the memory's *other* texture: the update reads last
    /// frame's picture through it while rendering into the one `bind_group` reads
    /// (K2). Swapped with `bind_group` each frame the update runs.
    memory_read: Option<wgpu::BindGroup>,
    /// shader-memory K12: index into `PassPlan::slot_sets` when the effect defines
    /// `fn tick` (every pass of the layer binds its slots' front texture).
    slots: Option<usize>,
    /// The pass's two bind groups (`bind_group`, `memory_read`) again, binding the
    /// slots' *other* texture: last frame's values once the tick flips the pair, what
    /// the tick reads through. Swapped with them each frame the tick runs.
    slots_alt: Option<(wgpu::BindGroup, Option<wgpu::BindGroup>)>,
    /// Index into `PassPlan::softs`: the layer's soft image (`sample_image_blur`),
    /// binding 14 of every group above.
    soft: Option<usize>,
    /// The group the soft image's writer draws this pass through: its uniforms and
    /// its image, binding 14 the dummy.
    soften: Option<wgpu::BindGroup>,

    /// This pass's `LayerParams` slot in the plan's uniform buffer (slot 0
    /// is the FrameState); its bind group points at that offset.
    pub slot: usize,
    pub bind_group: wgpu::BindGroup,
}

/// A pass's part in a [`LayerFade`].
#[derive(Clone, Copy)]
struct PassFade {
    /// Index into `PassPlan::fades`.
    slot: usize,
    /// The outgoing image's placement + encoding on this region, `None` when
    /// it didn't draw here (fades in from nothing).
    from: Option<(ImageRect, ImageEncoding)>,
}

/// A layer's `image` changing: the outgoing stream plays on beside the incoming
/// one (`PassPlan::images`) until `sample_image` has blended all the way over.
/// `sample_image` holds two images, so a third click mid-fade keeps whichever of
/// the two shows more ([`PassPlan::begin_clip_fades`]).
struct LayerFade {
    layer_id: String,
    /// `None` = fading in from nothing.
    outgoing: Option<LayerImage>,
    /// `None` = fading out to nothing.
    incoming: Option<usize>,
    seconds: f32,
    mode: u32,
    /// Set once the incoming clip shows its first frame, so the fade spends
    /// its whole length on both. Wall clock: the speed master bends clips,
    /// not the operator's fade, and at speed 0 this still ends.
    started: Option<Instant>,
    mix: f32,
    /// Some pass of the layer draws this frame (else nothing needs decoding).
    drawn: bool,
    /// The layer itself is new to the scene (a shader clip, a clip on a new
    /// layer): its whole output fades in, not just its image.
    enters: bool,
}

/// Layers the scene just removed, still drawing while they fade out. A plan of
/// their own, built from the scene they left: their drivers, picks and clips keep
/// going untouched and only `leaving` differs. No nesting: such a plan is never
/// given fades of its own.
struct RetiringLayers {
    plan: Box<PassPlan>,
    /// The pins it plays out under: a feed's piece its own, layers leaving a plan a
    /// copy of the leg's at the edit (`begin_clip_fades`); `None` = the leg's live table.
    overrides: Option<Arc<ParamOverrides>>,
    seconds: f32,
    mode: u32,
    /// Set once the plan that replaced them shows its clips, so what comes in
    /// and what goes out share one clock; at the latest [`RETIRE_WAIT`] after `since`.
    started: Option<Instant>,
    since: Instant,
    mix: f32,
    /// Where `mix` starts: a piece leaving a feed mid fade-in was already part way.
    head_start: f32,
}

/// An opened image input and the layer that reads it.
pub struct LayerImage {
    pub layer_id: String,
    /// Resolved file — with `layer_id`, the key a rebuild matches on.
    path: PathBuf,
    /// Shared only with the plan this one replaced on the same leg
    /// ([`Carry::Replace`]), which is dropped right after the swap — never
    /// with the other leg (playheads are per leg).
    source: Arc<Mutex<ImageSource>>,
    /// C5 playhead rate.
    pub rate: f32,
    /// Beat sync: one pass of the window lasts this many beats ([`ClipClock::beats`]
    /// drives the playhead; `rate` only says which way).
    beats: Option<f64>,
    /// Raw playhead = leg clock × `rate` + `offset_sec`. Zero for a freshly
    /// bound clip (the stateless C5 playhead; `restart` starts it at the in
    /// point instead); a rebuild that changes the rate moves it so the
    /// position holds (a rate slider bends playback, never jumps it).
    offset_sec: f64,
    /// On top of that while a beat-synced clip eases onto the beat.
    glide: Glide,
    /// Trim + bounce: maps the raw playhead into the clip.
    window: ClipWindow,
    /// Clip length, for `window` (0 for a still, which has no playhead).
    duration_sec: f64,
    /// Playhead advance over the last tick — the staleness tolerance.
    step_sec: f64,
    /// The texture shows the playhead frame (set in `tick`): passes bind
    /// it only then, so a stream waking from idle never flashes old frames.
    current: bool,
    /// A seamless loop's blend weight this tick (`LayerParamsGpu::seam`): 0
    /// between fades, and while the seam stream's frame hasn't landed.
    seam_mix: f32,
    /// The deck row this layer is aimed at exactly (a region id or
    /// `group:<id>`, the app's `targetOfSelect`), for `clip.energy`.
    target: Option<String>,
    /// This image is the target of the feed so named (`feeds.rs`), not a file:
    /// `path` is `feed:<name>`, the identity a rebuild matches on.
    feed: Option<String>,
    /// `clip.transport` pause: the raw playhead it froze at. Runtime only
    /// (never in scene.json); carried across rebuilds and TAKE like the
    /// position, dropped when the layer binds another file.
    paused: Option<f64>,
    /// A `clip.transport` seek, or a rebuild that changed the clip's window, is
    /// in flight: the frame on screen stays bound until the decoder reaches the
    /// new playhead, so a scrub or a dial move never blinks the clip transparent.
    seeking: bool,
}

/// One layer's clip as `clip.transport` reports it.
pub struct ClipTransport {
    /// Where the playhead is in the clip, seconds from its first frame.
    pub position_sec: f64,
    pub duration_sec: f64,
    pub fps: f64,
    pub frames: u32,
    pub rate: f32,
    pub paused: bool,
    /// The trim (`in`/`out`, fractions) and bounce the clip loops in.
    pub window: ClipWindow,
}

/// What a new plan inherits from the one it follows — the clip-continuity
/// rule: no operator or agent edit may restart, blank or jump a playing
/// clip.
#[derive(Clone, Copy)]
pub enum Carry<'a> {
    /// No predecessor (boot): clips open at the stateless playhead.
    Fresh,
    /// The plan this one replaces on the **same leg** (any scene edit,
    /// effect save, identity change, headless hot-reload): a clip it
    /// already plays for the same layer + file is handed on as-is — no
    /// reopen, no black frame, no texture swap — with its playhead held
    /// continuous across a rate change.
    Replace(&'a PassPlan),
    /// The **other** leg's plan (pull; design's rebuild after promote):
    /// streams are never shared across legs, so clips reopen, but at the
    /// same playhead (offsets copied) so the two legs stay frame-identical.
    Mirror(&'a PassPlan),
}

impl<'a> Carry<'a> {
    fn plan(self) -> Option<&'a PassPlan> {
        match self {
            Carry::Fresh => None,
            Carry::Replace(p) | Carry::Mirror(p) => Some(p),
        }
    }
}

/// shader-memory D1: ∫ value · d(clock) of one integrated dial on one layer, in f64,
/// from the dial's final per-frame value (drivers, modulation and the operator's pin
/// included). Integrates every tick, drawn or not, so unmuting a layer finds the
/// phase where `time × speed` would have put it.
struct Integrator {
    layer_id: String,
    param: String,
    /// The effect's name: a change of effect starts the integral over (as memory, K9).
    effect: String,
    how: Integrate,
    acc: f64,
    /// The clock at the last tick; `None` until the first, which starts `acc` at 0
    /// when the layer (or its effect) arrived in a running show, so a fired generator
    /// plays from the top of its cycle; in a cold build ([`Carry::Fresh`]: boot,
    /// `--still`, `--bench`, `fx_still`) at the closed form value × clock, what a
    /// scene file's constant dial integrates to.
    last: Option<f64>,
    from_zero: bool,
}

/// shader-memory K1–K10: one layer's memory in this plan. The textures are made on
/// the layer's first draw (an undrawn design layer holds none) and handed on by a
/// [`Carry::Replace`] rebuild that keeps the layer's effect, box and canvas (K9).
struct LayerMemory {
    layer_id: String,
    /// The effect's name: a change of effect starts the memory over (K9).
    effect: String,
    /// Steps a frame and scale (K13): a change of either is a new shape, so it
    /// starts over too.
    shape: MemoryShape,
    /// The effect calls `sample_feedback_blur`: the pair keeps mips (a change starts
    /// it over, like the shape).
    mips: bool,
    /// The memory in canvas pixels `[x0, y0, x1, y1]` ([`memory::memory_rect`]) and
    /// the canvas it was cut from: either changing starts it over.
    rect: [u32; 4],
    canvas: (u32, u32),
    /// `rect` in uv: `LayerParams.layer_box`.
    box_uv: [f32; 4],
    memory: Option<SharedMemory>,
    /// Which texture the passes' `bind_group`s read; realigned to `Memory::front` in
    /// `tick` (a plan built while its predecessor kept drawing may lag it).
    bound_front: usize,
    /// This frame (last tick): some pass of the layer draws; the update runs (it
    /// draws, the leg renders and `dt` > 0, K8/K10); `feedback_age()` of the frame's
    /// last update (K13: an earlier step reads it minus the steps after it).
    drawn: bool,
    run: bool,
    age: u32,
}

/// One layer's soft image in this plan (`sample_image_blur`): made with the plan for a
/// layer (or stage, or master effect) whose effect calls it, never shared between
/// plans (a retiring plan keeps drawing from its own).
struct LayerSoft {
    soft: crate::mips::SoftImage,
    /// This frame (last tick): some pass of the layer runs its effect and the leg
    /// renders, so the copy and its mips run ([`PassPlan::encode_soft`]).
    drawn: bool,
    /// The effect's `"gates_blur"` dials (indices into a pass's `scalars`): while
    /// all of them read 0 the soft image is skipped. Empty = always drawn.
    gates: Vec<usize>,
}

/// shader-memory K12 (M2): one layer's 64 slots in this plan. Made with the plan (2 KB)
/// or handed on by a [`Carry::Replace`] rebuild that keeps the layer id and effect name
/// (K9: box and canvas don't matter to slots).
struct LayerSlots {
    layer_id: String,
    effect: String,
    slots: SharedSlots,
    /// Which texture the passes' `bind_group`s read; realigned to `SlotsState::front`
    /// in `tick` (as a memory's `bound_front`).
    bound_front: usize,
    /// This frame (last tick): the tick runs (the layer draws, the leg renders,
    /// `dt` > 0, K8/K10), through this pass (index into `layer_passes`: the layer's first
    /// drawing region, lowest `region_index`); the age it sees (`slots_age()`).
    drawn: bool,
    run: bool,
    tick_pass: Option<usize>,
    age: u32,
}

/// shader-memory P1–P3: one layer's (or stage's) bake in this plan. `want` is the bake
/// for the current key, shared through `GpuContext::bakes` with every plan whose layer
/// has that key (the other leg, a TAKE, a feed); `shown` is what the passes read:
/// `want` once it has landed, until then the bake this layer showed in the plan this
/// one followed (a shader edit or a surface change keeps the old result up and swaps on
/// completion, P2), or none (a new layer doesn't draw until its first bake lands, then
/// fades in like any new layer). Holding the `Arc`s is what keeps a bake alive (P3).
struct LayerBake {
    layer_id: String,
    /// The effect's name: a bake is only carried to the same effect on the same box.
    effect: String,
    key: BakeKey,
    identity: RegionIdentity,
    label: String,
    want: Arc<Bake>,
    shown: Option<Arc<Bake>>,
}

/// §5.2 pick state for one layer. All member passes stay in the plan;
/// a re-pick only flips `active` flags — no plan rebuild, no GPU work.
/// The choice is `hash(layer_id, cycle) % members`: a pure function of
/// transport time, so runs are deterministic and the §5.6 design leg picks
/// the same region its promote will.
pub struct PickGroup {
    /// For diagnostics only — the choice hashes `pick_seed`, not this.
    layer_id: String,
    pick_seed: u32,
    /// `None` = `random_static` (cycle pinned to 0, picked on first tick).
    rate: Option<PickRate>,
    /// Indices into `layer_passes` (post z-sort), in resolved-selection order.
    pass_indices: Vec<usize>,
    last_cycle: Option<u64>,
}

/// Compiled pass plan. Rebuilt on every scene hot-reload — seamlessly: the
/// rebuild inherits its predecessor's clips via [`Carry`].
pub struct PassPlan {
    pub layer_passes: Vec<LayerPass>,
    /// shader-memory D1: one per (layer, integrated dial), carried by rebuilds and TAKE.
    integrators: Vec<Integrator>,
    /// shader-memory K1–K10: one per layer (or stage) whose effect defines `update`.
    memories: Vec<LayerMemory>,
    /// shader-memory K12: one per layer (or stage) whose effect defines `tick`.
    slot_sets: Vec<LayerSlots>,
    /// shader-memory P1–P3: one per layer (or stage) whose effect defines `prepare`.
    bakes: Vec<LayerBake>,
    /// One per layer (or stage, or master effect) whose effect calls `sample_image_blur`.
    softs: Vec<LayerSoft>,
    /// Transport seconds the last tick advanced, clamped (K8): `state.dt`.
    dt: f32,
    /// `--still`'s memory diagnosis is running: the update marks NaN/Inf (K14).
    pub diagnose_memory: bool,
    pub picks: Vec<PickGroup>,
    pub clear_color: wgpu::Color,
    /// The frame guard (`core/gpu_frame.rs`) caught the GPU refusing this
    /// plan's commands at this moment: it stays undrawn (its composite keeps
    /// the last good frame) and is retried every few seconds (§2.14).
    pub(crate) gpu_rejected_at: Option<std::time::Instant>,
    /// `WZRD_SPIKE=validation`: frames left that inject an invalid command
    /// (`u32::MAX` = until the plan is replaced). Always 0 in a show.
    pub(crate) spike_invalid: u32,
    /// C5 image inputs, one per layer that opened one. Owned by the plan
    /// so they travel through the promote pointer swap with it.
    pub images: Vec<LayerImage>,
    /// Non-fatal build problems (an image that failed to open: that layer
    /// draws nothing, the rest of the plan plays). Surfaced by `Core` in the
    /// apply reply + `hot_reload`.
    pub warnings: Vec<String>,
    /// This plan's leg transport at the last tick — the C5 playhead
    /// clock (× each layer's rate, or its beats).
    clock: ClipClock,
    /// The clock at which this plan's `time` and `beats` uniforms read 0: 0 on a leg (the
    /// transport's own), the moment a feed's piece starts to show
    /// ([`Self::take_over`]).
    time_origin: ClipClock,
    /// A piece that took over is held at its start (clips paused at their in
    /// point, `time` at 0) until its entering fade reaches this mix.
    held_until: Option<f32>,
    /// Every clip a drawing pass samples shows its playhead frame (last
    /// tick). Promote waits on this so a TAKE never projects a stale or
    /// unbound clip frame.
    clips_ready: bool,
    /// The plan's one uniform buffer (FrameState + every pass's LayerParams).
    uniforms: PlanUniforms,
    /// Per image: does any pass that samples it draw this frame? Computed
    /// once per tick, read by `encode_uploads`.
    drawn: Vec<bool>,
    /// A drawing pass samples a video clip (as of the last tick).
    draws_clips: bool,
    /// A drawing pass samples a feed's target (as of the last tick).
    draws_feeds: bool,
    /// The last tick wrote `uniforms` + uploaded them (`upload` was
    /// set) — so `encode_uploads` may patch a slot's bind flag on top.
    uniforms_fresh: bool,
    /// Every `clip.energy` param of this plan and what feeds it.
    clip_follows: Vec<PlanFollow>,
    /// Clip fades in flight; a finished one leaves `None` so slots stay valid
    /// (the list empties once all are done). Empty costs one branch per tick.
    fades: Vec<Option<LayerFade>>,
    /// Removed layers fading out on top of this plan.
    retiring: Vec<RetiringLayers>,
    /// This whole plan is [`RetiringLayers`]: its (mix, mode).
    leaving: Option<(f32, u32)>,
    /// What this plan was built from: what a removed layer plays out from.
    scene: SceneFile,
    /// A [`RetiringLayers`] plan kept only for its stages: a layer that stays but
    /// changed its source fades from a picture that must keep moving.
    stages_only: bool,
    /// With master effects: the picture the layers composite into (an entry of
    /// `images`), which the first one reads; the last renders into the leg's target.
    post_input: Option<usize>,
}

/// A master effect's pass. Where it renders is picked per frame
/// ([`PassPlan::encode_post`]): the picture the next running one reads.
#[derive(Clone, Copy)]
struct PostPass {
    /// Its mask is white, not the regions' union: a `canvas` layer lights the frame.
    spill: bool,
}

/// One entry of a plan's flat run order: a stage or a layer's own effect.
struct RunLayer {
    spec: LayerSpec,
    /// A stage: the layer or stage that reads its output.
    feeds: Option<String>,
    /// Its `image` is the previous entry's output, whatever its params say.
    fed: bool,
    /// A master effect: its `feeds` is the next one (none for the last).
    post: bool,
    /// The scene layer whose chain this entry is (a layer's own id; a master
    /// effect's own): a clip moving along it, as an effect is added or taken off
    /// in front of it, keeps its stream ([`images::image_target`]).
    chain: String,
}

/// A `clip.energy` param and the clip on its target (`None` = nothing plays
/// there, the param reads 0).
struct PlanFollow {
    follow: crate::drivers::ClipFollow,
    source: Option<(usize, Arc<crate::clip_envelope::ClipEnvelope>)>,
}

/// A plan's uniform buffer: slot 0 = FrameState, slot `1 + k` = pass k's
/// LayerParams, each slot `stride` bytes (the larger struct, rounded up to the
/// device's uniform offset alignment). Per plan (§5.6 full-control-switch): the
/// two legs tick with *different* contexts (own transport speed, own
/// audioListen), and the buffer travels with the plan through the promote
/// pointer swap (the bind groups reference it). Filled CPU-side in `bytes` and
/// uploaded with **one** `write_buffer` per rendered tick — wgpu-core allocates
/// a staging buffer per `write_buffer` call, so per-pass writes cost O(passes)
/// allocations.
struct PlanUniforms {
    buffer: wgpu::Buffer,
    bytes: Vec<u8>,
    stride: usize,
}

const FRAME_STATE_SIZE: usize = std::mem::size_of::<FrameStateGpu>();
const LAYER_PARAMS_SIZE: usize = std::mem::size_of::<LayerParamsGpu>();

impl PlanUniforms {
    /// Room for the FrameState and `passes` LayerParams, all zero but slot 0.
    fn new(gpu: &GpuContext, passes: usize) -> Self {
        let align = gpu.device.limits().min_uniform_buffer_offset_alignment.max(16) as usize;
        let stride = LAYER_PARAMS_SIZE.max(FRAME_STATE_SIZE).div_ceil(align) * align;
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plan uniforms"),
            size: (stride * (passes + 1)) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut uniforms = Self { buffer, bytes: vec![0u8; stride * (passes + 1)], stride };
        uniforms.write(0, bytemuck::bytes_of(&FrameStateGpu::zeroed(gpu.composite_width, gpu.composite_height)));
        uniforms
    }

    fn write(&mut self, slot: usize, data: &[u8]) {
        let at = slot * self.stride;
        self.bytes[at..at + data.len()].copy_from_slice(data);
    }

    /// What slot `slot`'s LayerParams hold (CPU side: as last written).
    fn params(&self, slot: usize) -> LayerParamsGpu {
        let at = slot * self.stride;
        bytemuck::pod_read_unaligned(&self.bytes[at..at + LAYER_PARAMS_SIZE])
    }

    /// Upload every slot (one staging allocation).
    fn upload(&self, gpu: &GpuContext) {
        gpu.queue.write_buffer(&self.buffer, 0, &self.bytes);
    }

    /// Upload the LayerParams of slots `lo..=hi` (one staging allocation).
    fn upload_slots(&self, gpu: &GpuContext, lo: usize, hi: usize) {
        let (a, b) = (lo * self.stride, hi * self.stride + LAYER_PARAMS_SIZE);
        gpu.queue.write_buffer(&self.buffer, a as u64, &self.bytes[a..b]);
    }

    fn binding(&self, slot: usize, size: usize) -> wgpu::BufferBinding<'_> {
        wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: (slot * self.stride) as u64,
            size: wgpu::BufferSize::new(size as u64),
        }
    }

    /// The bind group a pass draws through: its uniform slot, its image (and the
    /// one its fade leaves), its textures, and the mask of its kind: a stage's and a
    /// canvas layer's white one (slice 0), else the atlas.
    fn bind_group(
        &self,
        gpu: &GpuContext,
        pass: PassBinding<'_>,
        image: Option<&wgpu::TextureView>,
        from: Option<&wgpu::TextureView>,
        textures: PassTextures<'_>,
    ) -> wgpu::BindGroup {
        let frame = self.binding(0, FRAME_STATE_SIZE);
        let params = self.binding(pass.slot, LAYER_PARAMS_SIZE);
        let id = pass.layer_id;
        if let Some(spill) = pass.post {
            post_bind_group(gpu, &format!("layer bg [{id} post]"), frame, params, image, textures, spill)
        } else if pass.stage {
            white_mask_bind_group(gpu, &format!("layer bg [{id} stage]"), frame, params, image, from, textures)
        } else if pass.canvas {
            white_mask_bind_group(gpu, &format!("layer bg [{id} canvas]"), frame, params, image, from, textures)
        } else {
            let label = format!("layer bg [{id} slice {}]", pass.slice);
            layer_bind_group(gpu, &label, frame, params, image, from, textures)
        }
    }
}

/// What [`PlanUniforms::bind_group`] needs to know of a pass.
#[derive(Clone, Copy)]
struct PassBinding<'a> {
    layer_id: &'a str,
    slot: usize,
    stage: bool,
    canvas: bool,
    slice: u32,
    /// A master effect, and its `spill`.
    post: Option<bool>,
}

impl LayerPass {
    fn binding(&self) -> PassBinding<'_> {
        PassBinding {
            layer_id: &self.layer_id,
            slot: self.slot,
            stage: self.stage.is_some(),
            canvas: self.canvas,
            slice: self.slice,
            post: self.post.map(|p| p.spill),
        }
    }
}

impl PassPlan {
    /// An edge-fade bake landed: draw from its slices, and if the atlas grew
    /// re-point the bind groups at the new texture. No rebuild, so nothing a
    /// plan is playing is touched, and members stay as they were until TAKE.
    pub fn feather_landed(&mut self, gpu: &GpuContext, pack: &LoadedPack, atlas_grew: bool) {
        for k in 0..self.layer_passes.len() {
            let pass = &mut self.layer_passes[k];
            if pass.stage.is_some() || pass.canvas || pass.post.is_some() {
                continue; // its mask isn't the atlas
            }
            pass.slice = pack.feather.draw_slice(pass.group.as_deref(), pass.region_slice);
            if atlas_grew {
                self.rebind(gpu, k);
            }
        }
    }

    /// The surface textures swapped or grew ([`crate::surface::SurfaceGpu::poll`]):
    /// re-point every bind group, fading-out layers too.
    pub fn surface_landed(&mut self, gpu: &GpuContext) {
        for k in 0..self.layer_passes.len() {
            self.rebind(gpu, k);
        }
        for r in &mut self.retiring {
            r.plan.surface_landed(gpu);
        }
    }

    /// Rebuild a pass's bind groups as things stand (its image + its fade's outgoing
    /// one): `bind_group` reads its memory's front texture and its slots' front,
    /// `memory_read` the memory's other texture (a memory pass), `slots_alt` both of
    /// those with the slots' other texture (a slots pass).
    fn rebind(&mut self, gpu: &GpuContext, k: usize) {
        let pass = &self.layer_passes[k];
        let lm = pass.memory.map(|m| &self.memories[m]);
        let mem = lm.and_then(|m| m.memory.as_ref().map(|mem| (memory::lock(mem), m.bound_front)));
        let slots = pass.slots.map(|s| (&self.slot_sets[s].slots, self.slot_sets[s].bound_front));
        let feedback = |other: bool| mem.as_ref().map(|(g, f)| g.view(if other { 1 - f } else { *f }));
        let slot_view = |other: bool| slots.map(|(sl, f)| sl.view(if other { 1 - f } else { f }));
        let pair = |other_slots: bool| {
            let main = self.bind_group_reading(gpu, pass, feedback(false), slot_view(other_slots));
            let read = mem.is_some().then(|| self.bind_group_reading(gpu, pass, feedback(true), slot_view(other_slots)));
            (main, read)
        };
        let (main, read) = pair(false);
        let alt = slots.is_some().then(|| pair(true));
        drop(mem);
        // The soft image's writer reads the pass's image through a group that binds
        // nothing else of the layer's (the soft image itself is its target).
        let soften = pass.soft.map(|_| {
            let (image, from) = self.pass_images(pass);
            let textures = PassTextures {
                image_seam: image.as_ref().and_then(|s| s.seam_view()),
                image_from_seam: from.as_ref().and_then(|s| s.seam_view()),
                ..Default::default()
            };
            let (image, from) = (image.as_ref().map(|s| s.view()), from.as_ref().map(|s| s.view()));
            self.uniforms.bind_group(gpu, pass.binding(), image, from, textures)
        });
        let pass = &mut self.layer_passes[k];
        pass.bind_group = main;
        pass.memory_read = read;
        pass.slots_alt = alt;
        pass.soften = soften;
    }

    /// A pass's image and the one its clip fade is leaving, locked.
    fn pass_images(&self, pass: &LayerPass) -> (Option<MutexGuard<'_, ImageSource>>, Option<MutexGuard<'_, ImageSource>>) {
        let source = pass.image.map(|(i, ..)| self.images[i].source());
        let from = pass
            .fade
            .and_then(|f| self.fades[f.slot].as_ref())
            .and_then(|f| f.outgoing.as_ref())
            .map(LayerImage::source);
        (source, from)
    }

    fn bind_group_reading(
        &self,
        gpu: &GpuContext,
        pass: &LayerPass,
        feedback: Option<&wgpu::TextureView>,
        slots: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let prepared = pass.bake.and_then(|b| self.bakes[b].shown.as_ref()).map(|b| b.view());
        let (source, from) = self.pass_images(pass);
        let soft = pass.soft.map(|s| self.softs[s].soft.view());
        let textures = PassTextures {
            feedback,
            prepared,
            slots,
            soft,
            image_seam: source.as_ref().and_then(|s| s.seam_view()),
            image_from_seam: from.as_ref().and_then(|s| s.seam_view()),
        };
        let (image, from) = (source.as_ref().map(|s| s.view()), from.as_ref().map(|s| s.view()));
        self.uniforms.bind_group(gpu, pass.binding(), image, from, textures)
    }

    /// Evaluate every driver-bound scalar against the current transport +
    /// audio state and write the result + per-layer colours into each
    /// drawing pass's uniform slot. `&mut` because §5.2 pick state (active
    /// flags, cycle counters) advances here. The §5.5 override table wins
    /// over the scene-authored value wherever a (layer, param) entry
    /// exists.
    ///
    /// `upload` = this leg renders this frame. Clock, picks, faders and
    /// clip readiness advance either way; the uniform upload (the only GPU
    /// work here) happens only when the composite will be drawn. Every
    /// drawing pass is rewritten on every uploading tick, so a pass that
    /// was skipped (picked out, faded to 0, leg unrendered) is current the
    /// first frame it draws again.
    /// A drawing pass samples a feed (as of the last tick). The feed renders
    /// only on frames its reader renders, so such a leg can't be fed in
    /// place of a render: [`Self::feed_clips`] doesn't reach a feed's clips.
    pub fn draws_feeds(&self) -> bool {
        self.draws_feeds
    }

    /// A frame this plan sits out but renders again soon (§2.6: a design leg
    /// paced to its preview's rate): every drawn clip gets this frame's
    /// playhead — the want at the per-frame stride the decoder prefetches
    /// along, ready frames that can no longer show handed back — without a
    /// copy or a composite. So the next render finds its frame decoded and no
    /// stale frame comes from the sparse cadence. Call after [`Self::tick`],
    /// then [`Self::after_submit`] after the frame's submit.
    pub fn feed_clips(&mut self) {
        for (img, &drawn) in self.images.iter().zip(&self.drawn) {
            if drawn {
                img.advance(None, self.clock);
            }
        }
        for r in &mut self.retiring {
            r.plan.feed_clips();
        }
        for fade in self.fades.iter().flatten().filter(|f| f.drawn) {
            if let Some(out) = &fade.outgoing {
                out.source().feed(out.playhead(self.clock), out.window);
            }
        }
    }

    pub fn tick(&mut self, gpu: &GpuContext, ctx: &FrameContext, overrides: &ParamOverrides, upload: bool) {
        self.tick_bakes(gpu);
        let prev_clock = std::mem::replace(&mut self.clock, ClipClock::of(ctx));
        let dt = self.clock.sec - prev_clock.sec;
        let grid_jumped = (self.clock.beats - prev_clock.beats - dt * self.clock.beats_per_sec).abs() > 0.02;
        // K8: what the transport advanced (speed master applied, 0 when paused),
        // capped so a hitch can't blow up a simulation.
        self.dt = dt.clamp(0.0, MAX_MEMORY_DT) as f32;
        // §5.2 picks — re-roll when a group's cycle counter changes. The
        // choice is stateless (pure hash of layer id + cycle), so there's
        // no RNG to seed or persist.
        let mut changes: Vec<(usize, usize)> = Vec::new();
        for (gi, group) in self.picks.iter_mut().enumerate() {
            let cycle = group.rate.as_ref().map(|r| r.cycle(ctx)).unwrap_or(0);
            if group.last_cycle != Some(cycle) {
                group.last_cycle = Some(cycle);
                changes.push((gi, pick_choice(group.pick_seed, cycle, group.pass_indices.len())));
            }
        }
        for (gi, choice) in changes {
            let indices = std::mem::take(&mut self.picks[gi].pass_indices);
            for (pos, &pi) in indices.iter().enumerate() {
                self.layer_passes[pi].active = pos == choice;
            }
            if let Some(&pi) = indices.get(choice) {
                log::debug!(
                    "pick[{}]: cycle {:?} -> region {:?} ({}/{})",
                    self.picks[gi].layer_id,
                    self.picks[gi].last_cycle,
                    self.layer_passes[pi].slice,
                    choice + 1,
                    indices.len()
                );
            }
            self.picks[gi].pass_indices = indices;
        }
        // Operator layer faders. Solo is plan-wide: any soloed layer
        // silences every layer that isn't.
        let any_solo = self
            .layer_passes
            .iter()
            .filter(|p| p.post.is_none())
            .any(|p| layer_flag(overrides, &p.layer_id, LAYER_SOLO));
        for pass in &mut self.layer_passes {
            // A stage feeds its layer, whose own fader is the one the operator has.
            // A master effect has no fader: the picture runs through it or past it.
            let own = pass.stage.is_some() || pass.post.is_some();
            pass.opacity = if own { 1.0 } else { layer_opacity(overrides, &pass.layer_id, any_solo) };
            pass.dry = overrides.get(&pass.layer_id, LAYER_BYPASS).map_or(0.0, |v| v.clamp(0.0, 1.0));
            pass.bypass = pass.dry >= 1.0;
            // P2: no bake to read yet, nothing to draw (nor decode, nor update). A
            // master effect hands the picture on meanwhile: the chain never breaks.
            if pass.bake.is_some_and(|b| self.bakes[b].shown.is_none()) {
                if pass.post.is_some() {
                    pass.bypass = true;
                } else {
                    pass.opacity = 0.0;
                }
            }
        }

        // Per image: does any drawing pass sample it this frame (once per
        // tick; `encode_uploads` reuses it).
        self.drawn.clear();
        self.drawn.resize(self.images.len(), false);
        for p in self.layer_passes.iter().filter(|p| p.stage.is_none()) {
            if let Some((i, _, _)) = p.image {
                self.drawn[i] |= p.active && p.opacity > 0.0;
            }
        }
        // A stage runs only for a reader that draws, last stage first: a muted or
        // picked-out layer costs nothing upstream.
        // A stage at strength 0 that reads another stage has no pass at all: the stage
        // before it renders straight into the picture its reader reads (`handed`:
        // skipped stage's input → where to render instead). The chain's first stage
        // still runs at 0: its pass is what places the clip in the layer's box. A
        // fading stage runs too (its fade lives in its own `sample_image`).
        let mut handed: Vec<(usize, usize)> = Vec::new();
        for k in (0..self.layer_passes.len()).rev() {
            let Some(output) = self.layer_passes[k].stage else { continue };
            let input = self.layer_passes[k].image.map(|(i, _, _)| i);
            let upstream = input.filter(|i| self.layer_passes.iter().any(|p| p.stage == Some(*i)));
            let pass = &mut self.layer_passes[k];
            pass.active = self.drawn[output] && pass.opacity > 0.0;
            if let Some(i) = input {
                self.drawn[i] |= pass.active;
            }
            let out = handed.iter().find(|h| h.0 == output).map_or(output, |h| h.1);
            pass.stage_out = pass.active.then_some(out);
            if let Some(i) = upstream.filter(|_| pass.active && pass.bypass && pass.fade.is_none()) {
                pass.stage_out = None;
                handed.push((i, out));
            }
        }

        // Which clips show their playhead frame. A stream that sat idle
        // (muted, picked out, design leg unrendered) holds an old frame; it
        // stays unbound (transparent) for the frame or two the decoder
        // needs, instead of flashing stale content.
        let mut ready = true;
        let mut draws_clips = false;
        let mut draws_feeds = false;
        for (img, &drawn) in self.images.iter_mut().zip(&self.drawn) {
            if grid_jumped {
                img.ride_over(prev_clock, dt.max(0.0), self.clock);
            }
            img.step_sec = if img.paused.is_some() { 0.0 } else { dt * img.speed(self.clock) };
            let source = img.source.lock().unwrap_or_else(|e| e.into_inner());
            let (on_playhead, seam) = img.shows(&source, self.clock);
            // A clip binds once mid-fade only with both of its pictures up (no
            // jump from one to the blend); once bound, a seam frame late by a
            // frame or two only holds the blend back. A seek keeps the old
            // frame up until the decoder lands (no blink).
            img.current = (on_playhead && (seam.is_some() || img.current)) || (img.seeking && source.has_frame());
            img.seam_mix = seam.unwrap_or(0.0);
            img.seeking &= !on_playhead;
            // A reader counts: the feed renders only when it does, and the feed's
            // decoders need a per-frame playhead just the same.
            draws_clips |= drawn && (source.is_clip() || img.feed.is_some());
            draws_feeds |= drawn && img.feed.is_some();
            drop(source);
            ready &= !drawn || img.current;
        }
        for out in self.fades.iter_mut().flatten().filter_map(|f| f.outgoing.as_mut()) {
            if grid_jumped {
                out.ride_over(prev_clock, dt.max(0.0), self.clock);
            }
            let seam = out.shows(&out.source(), self.clock).1;
            out.seam_mix = seam.unwrap_or(0.0);
        }
        self.clips_ready = ready;
        self.draws_clips = draws_clips;
        self.draws_feeds = draws_feeds;
        self.uniforms_fresh = upload;
        if !self.fades.is_empty() || !self.retiring.is_empty() {
            self.advance_clip_fades(gpu);
        }
        if self.held_until.is_some() {
            if self.fades.is_empty() {
                self.release_start();
            } else {
                self.time_origin = self.clock;
            }
        }
        for r in &mut self.retiring {
            r.plan.leaving = Some((r.mix, r.mode));
            r.plan.tick(gpu, ctx, r.overrides.as_deref().unwrap_or(overrides), upload);
            self.draws_clips |= r.plan.draws_clips();
            self.draws_feeds |= r.plan.draws_feeds;
        }

        for f in &self.clip_follows {
            let value = f.source.as_ref().map_or(0.0, |(i, envelope)| {
                envelope.at(f.follow.feature, self.images[*i].playhead(self.clock))
            });
            f.follow.set(value);
        }

        self.tick_memories(gpu, upload);
        self.tick_slots(upload);
        // A soft image is remade on the frames its layer's effect runs and one of
        // the dials that gate its blur (if it names any) is up.
        let stages_only = self.stages_only;
        for (s, soft) in self.softs.iter_mut().enumerate() {
            soft.drawn = upload
                && self.layer_passes.iter().any(|p| {
                    p.soft == Some(s)
                        && p.active
                        && p.opacity > 0.0
                        && !p.bypass
                        && (p.stage.is_some() || !stages_only)
                        && (soft.gates.is_empty()
                            || soft.gates.iter().any(|&i| {
                                let ridden = p.scalar_names.get(i).and_then(|n| overrides.get(&p.layer_id, n));
                                ridden.or_else(|| p.scalars.get(i).map(|v| v.eval(ctx))).is_some_and(|v| v != 0.0)
                            }))
                });
        }

        // D1: integrate every tick, whether or not this frame uploads.
        for k in 0..self.integrators.len() {
            let it = &self.integrators[k];
            let value = overrides.get(&it.layer_id, &it.param).or_else(|| {
                self.layer_passes.iter().find(|p| p.layer_id == it.layer_id).and_then(|p| {
                    let i = p.scalar_names.iter().position(|n| *n == it.param)?;
                    Some(p.scalars[i].eval(ctx))
                })
            });
            let clock = it.clock(ctx);
            if let Some(v) = value {
                self.integrators[k].step(v as f64, clock);
            }
        }

        if !upload {
            return;
        }

        // Audio reads go through `ctx` so the §5.4 audio-listen master scales
        // the FrameState uniform (what user WGSL sees) and the drivers alike.
        let frame = FrameStateGpu {
            time: (self.clock.sec - self.time_origin.sec) as f32,
            beats: (self.clock.beats - self.time_origin.beats) as f32,
            bar_phase: phase01(ctx.bar_time()),
            beat_phase: phase01(ctx.beat_time()),
            bpm: ctx.bpm,
            audio_low: ctx.band(crate::osc::AudioBand::Low),
            audio_mid: ctx.band(crate::osc::AudioBand::Mid),
            audio_high: ctx.band(crate::osc::AudioBand::High),
            onset_low: ctx.onset(crate::osc::AudioBand::Low, 0.18),
            onset_mid: ctx.onset(crate::osc::AudioBand::Mid, 0.15),
            onset_high: ctx.onset(crate::osc::AudioBand::High, 0.10),
            dt: self.dt,
            ..FrameStateGpu::zeroed(gpu.composite_width, gpu.composite_height)
        }
        .with_surface(gpu);
        self.uniforms.write(0, bytemuck::bytes_of(&frame));

        // Per-pass params. Driver evaluation is cheap (a few muls + a few
        // atomic loads); we don't bother with dirty tracking. Passes that
        // don't draw this frame (picked out, faded to 0) skip the fill —
        // their slot is refreshed on the tick that brings them back.
        for pass in &self.layer_passes {
            if !pass.active || pass.opacity <= 0.0 {
                continue;
            }
            let mut scalars = [0.0f32; MAX_SCALAR_PARAMS];
            let n = pass.scalars.len().min(MAX_SCALAR_PARAMS);
            for (i, (s, out)) in pass.scalars.iter().zip(&mut scalars).enumerate() {
                *out = pass
                    .scalar_names
                    .get(i)
                    .and_then(|name| overrides.get(&pass.layer_id, name))
                    .unwrap_or_else(|| s.eval(ctx));
            }
            let mut params = LayerParamsGpu::build(
                pass.slice,
                pass.effect_id,
                &pass.identity,
                &scalars[..n],
                &pass.colors,
            );
            params.opacity = pass.opacity;
            params.bypass = if pass.bypass { 1.0 } else { pass.dry };
            params.blend_alpha = pass.blend.alpha_code();
            for &(i, k) in &pass.integrated {
                params.params_i[i / 4][i % 4] = self.integrators[k].shader_value();
            }
            // A clip binds only once its first frame has landed (the zeroed
            // texture would read as a colour cast under HAP Q's YCoCg).
            if let Some((i, b, enc)) = pass.image {
                if self.images[i].current {
                    params = params.with_image(b, enc);
                    params.seam[0] = self.images[i].seam_mix;
                }
            }
            params.sdf = gpu.surface.sdf_params(&pass.sdf_shape);
            if let Some(lm) = pass.memory.map(|m| &self.memories[m]).filter(|m| m.memory.is_some()) {
                params = params.with_memory(lm.box_uv, lm.age, self.diagnose_memory, lm.shape.scale_code);
            }
            if let Some(k) = pass.slots {
                params = params.with_slots(self.slot_sets[k].age);
            }
            if let Some(lb) = pass.bake.map(|b| &self.bakes[b]).filter(|b| b.shown.is_some()) {
                params = params.with_prepared(lb.key.box_uv());
            }
            if let Some(f) = pass.fade {
                if let Some(fade) = &self.fades[f.slot] {
                    params = if fade.enters {
                        params.with_layer_fade(fade.mix, fade.mode, false)
                    } else {
                        params.seam[1] = fade.outgoing.as_ref().map_or(0.0, |o| o.seam_mix);
                        params.with_fade(f.from, fade.mix, fade.mode)
                    };
                }
            }
            if let Some((mix, mode)) = self.leaving.filter(|_| pass.stage.is_none()) {
                params = params.with_layer_fade(mix, mode, true);
            }
            self.uniforms.write(pass.slot, bytemuck::bytes_of(&params));
        }
        // One staging allocation per leg per rendered frame.
        self.uniforms.upload(gpu);
    }

    /// Swap one scalar of a layer in place (`live.setParam`): no rebuild, the
    /// next tick reads the new value. The param's uniform slot is the same
    /// whatever drives it. False when the layer has no such scalar.
    pub fn set_scalar(
        &mut self,
        layer: &str,
        param: &str,
        value: &ScalarValue,
        pack: &LoadedPack,
        warnings: &mut Vec<String>,
    ) -> bool {
        let mut found = false;
        for pass in self.layer_passes.iter_mut().filter(|p| p.layer_id == layer) {
            if let Some(i) = pass.scalar_names.iter().position(|n| n == param) {
                if let Some(slot) = pass.scalars.get_mut(i) {
                    *slot = value.clone();
                    found = true;
                }
            }
        }
        if found {
            self.clip_follows = plan_follows(&self.layer_passes, &self.images, pack, warnings);
        }
        found
    }

    /// Snapshot the plan's pipeline cache keys — the §5.6 cross-leg eviction
    /// guard consults both legs' sets so a design-side edit can never drop a
    /// pipeline the live plan still draws with.
    pub fn pipeline_keys(&self) -> impl Iterator<Item = &str> {
        let retiring = self.retiring.iter().flat_map(|r| &r.plan.layer_passes);
        self.layer_passes.iter().chain(retiring).map(|p| p.pipeline_key.as_str())
    }

    /// Snapshot every scalar param across the plan's layers for the
    /// `drivers` telemetry channel. Slices belonging to the same layer
    /// share params, so rows are deduped by layer id. §5.5 overrides are
    /// reported as the live value (matching what the shader receives), with
    /// `overridden` flagged so the UI can mark the row.
    pub fn driver_rows(&self, ctx: &FrameContext, overrides: &ParamOverrides) -> Vec<DriverRow> {
        let mut seen = std::collections::HashSet::new();
        let mut rows = Vec::new();
        for pass in &self.layer_passes {
            if !seen.insert(pass.layer_id.as_str()) {
                continue;
            }
            for (i, scalar) in pass.scalars.iter().enumerate() {
                let name = pass
                    .scalar_names
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("param_{i}"));
                let over = overrides.get(&pass.layer_id, &name);
                rows.push(DriverRow {
                    layer_id: pass.layer_id.clone(),
                    param_name: name,
                    source: scalar.describe(),
                    value: over.unwrap_or_else(|| scalar.eval(ctx)),
                    affects: pass.sibling_count,
                    overridden: over.is_some(),
                });
            }
        }
        rows
    }
}

/// Reserved override params (the `@` prefix can't collide with a WGSL input
/// name) carrying the operator's per-layer mixer state. They ride the §5.5
/// override table, so they are per leg, zero-rebuild, copied by
/// promote/pull and persisted in the session sidecar for free.
pub const LAYER_OPACITY: &str = "@opacity";
pub const LAYER_MUTE: &str = "@mute";
pub const LAYER_SOLO: &str = "@solo";
/// Take one effect out of a chain without a rebuild (> 0.5 = on), keyed by the stage's
/// id (or the layer's, for its own effect): the pass hands on what it reads.
pub const LAYER_BYPASS: &str = "@bypass";
/// Layer pins the engine no longer has. Old sidecars and feed writes still carry them
/// (rule 11: old files load forever), so they are dropped silently, never refused.
/// `@wall` confined a layer's light to `wall_weight` (removed 2026-11-07: layers do
/// that natively; the Wall correction master is a different feature).
pub const RETIRED_LAYER_PINS: &[&str] = &["@wall"];

fn layer_flag(overrides: &ParamOverrides, layer: &str, key: &str) -> bool {
    overrides.get(layer, key).is_some_and(|v| v > 0.5)
}

/// Effective fader for one layer: `@opacity` (default 1, clamped 0..1),
/// zeroed by `@mute`, or by another layer's `@solo` when this one isn't.
pub(crate) fn layer_opacity(overrides: &ParamOverrides, layer: &str, any_solo: bool) -> f32 {
    if layer_flag(overrides, layer, LAYER_MUTE)
        || (any_solo && !layer_flag(overrides, layer, LAYER_SOLO))
    {
        return 0.0;
    }
    overrides
        .get(layer, LAYER_OPACITY)
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(1.0)
}

/// Shared by plan build and the §5.6 probe pre-analysis (which needs to know
/// which pipelines a scene would pull in before building anything).
pub(crate) fn resolve_effect_def(layer: &LayerSpec, registry: &EffectRegistry) -> Result<EffectDef> {
    match &layer.effect {
        EffectRef::Named(name) => registry.resolve_named(name),
        EffectRef::Inline(spec) => {
            // serde gives us a generic value; convert via the inline spec type.
            let inline_spec: InlineEffectSpec =
                serde_json::from_value(spec.clone()).map_err(|e| {
                    anyhow!(
                        "layer {:?}: invalid inline effect spec ({e})",
                        layer.id
                    )
                })?;
            registry.resolve_inline(&inline_spec)
        }
    }
}

fn phase01(t: f32) -> f32 {
    let mut x = t.fract();
    if x < 0.0 {
        x += 1.0;
    }
    x
}

/// FNV-1a 32-bit. Used instead of `DefaultHasher` because the seed must be
/// stable across runs, builds, and std versions — region_seed and pick
/// choices are part of the deterministic-replay contract (§5.2).
fn fnv1a(s: &str) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for b in s.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Stable per-region random in [0, 1) from a region id.
fn seed01(id: &str) -> f32 {
    // 24-bit mantissa-safe fraction: exact in f32, uniform enough.
    (fnv1a(id) >> 8) as f32 / (1u32 << 24) as f32
}

/// The §5.2 pick function: member index for (layer, cycle). splitmix64
/// finalizer decorrelates consecutive cycles so "every 4 bars pick a new
/// leaf" doesn't walk a visible pattern.
fn pick_choice(pick_seed: u32, cycle: u64, member_count: usize) -> usize {
    if member_count <= 1 {
        return 0;
    }
    let mut z = ((pick_seed as u64) << 32) ^ cycle;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z % member_count as u64) as usize
}
