//! Compositor — turns a parsed scene + loaded pack into a linear pass plan
//! and executes it each frame (§3.6 "Internal compile step — pass plan").
//!
//! Phase 3 widens the Phase 2 plan: per-layer scalar drivers are evaluated
//! each frame, the shared `FrameState` uniform feeds clock + audio into every
//! pass, and project-local / inline WGSL effects each get their own pipeline
//! cached by the gpu layer. The render-thread per-frame work is still tiny —
//! evaluate drivers, fill each drawing pass's slot of the plan's one
//! uniform buffer (one `write_buffer` per leg), draw three verts per pass.
//!
//! A layer's `stages` (roadmap §5.15) render offscreen first, each into a
//! canvas-sized texture the next one reads as its `image`
//! ([`PassPlan::encode_stages`]); only the layer's own effect reaches the composite.

use anyhow::{anyhow, Result};

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use crate::drivers::{ClipFadeSpec, FrameContext, ParamOverrides, PickRate, ScalarValue};
use crate::telemetry::DriverRow;
use crate::effects::{
    Bounds, LayerEffect, EffectDef, EffectKind, EffectRegistry, ImageDefault, ImageFit, ImageParam, ImagePlace, ImagePlacement,
    InlineEffectSpec, Integrate, IntegrateClock, MemoryShape, MAX_SCALAR_PARAMS,
};
use crate::gpu::{
    canvas_bind_group, layer_bind_group, stage_bind_group, FrameStateGpu, GpuContext, ImageEncoding, RegionIdentity, LayerParamsGpu,
    PassTextures,
    BUILTIN_PIPELINE_KEY,
};
use crate::memory::{self, Memory, SharedMemory, SharedSlots, Slots};
use crate::prepare::{Bake, BakeKey};
use crate::video::{ClipWindow, ImageSource};
use crate::pack::LoadedPack;
use crate::scene::{resolve_selector, LayerSpec, EffectRef, PickMode, SceneFile};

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
    pub z: i32,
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
    /// The `@wall` override (0..1, shader-memory W1), folded in [`PassPlan::tick`];
    /// always 0 on a stage (a chain gates once, at the layer's own effect).
    pub wall: f32,
    /// C5 image for this pass — index into `PassPlan::images`, placement
    /// rect (uv) and texel encoding — when its layer opened one; `None` =
    /// `sample_image` is transparent.
    pub image: Option<(usize, [f32; 4], ImageEncoding)>,
    /// This pass's part in a clip fade on its layer.
    fade: Option<PassFade>,
    /// What `region_sdf` measures for this pass (sorted region slices): its region,
    /// or the layer's whole target for a merged layer, a canvas layer and a stage.
    sdf_shape: Vec<u32>,
    /// A chain stage: renders offscreen into this entry of `PassPlan::images`, one
    /// pass over its layer's whole box, never into the composite. These sort first
    /// in `layer_passes`, upstream first.
    stage: Option<usize>,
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
    from: Option<([f32; 4], ImageEncoding)>,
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
    /// A feed's piece leaves under its own overrides; otherwise the owning leg's apply.
    overrides: Option<Arc<ParamOverrides>>,
    seconds: f32,
    mode: u32,
    /// Set once the plan that replaced them shows its clips, so what comes in
    /// and what goes out share one clock.
    started: Option<Instant>,
    mix: f32,
    /// Where `mix` starts: a piece leaving a feed mid fade-in was already part way.
    head_start: f32,
}

impl LayerFade {
    /// The same fade on the plan that replaces this one, `incoming` re-indexed.
    fn continued(&self, incoming: Option<usize>) -> Self {
        Self {
            layer_id: self.layer_id.clone(),
            outgoing: self.outgoing.as_ref().map(LayerImage::handed_on),
            incoming,
            ..*self
        }
    }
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
    /// Raw playhead = leg clock × `rate` + `offset_sec`. Zero for a freshly
    /// bound clip (the stateless C5 playhead; `restart` starts it at the in
    /// point instead); a rebuild that changes the rate moves it so the
    /// position holds (a rate slider bends playback, never jumps it).
    offset_sec: f64,
    /// Trim + bounce: maps the raw playhead into the clip.
    window: ClipWindow,
    /// Clip length, for `window` (0 for a still, which has no playhead).
    duration_sec: f64,
    /// Playhead advance over the last tick — the staleness tolerance.
    step_sec: f64,
    /// The texture shows the playhead frame (set in `tick`): passes bind
    /// it only then, so a stream waking from idle never flashes old frames.
    current: bool,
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
    /// A `clip.transport` seek is in flight: the frame on screen stays bound
    /// until the decoder reaches the new playhead, so a scrub never blinks
    /// the clip transparent.
    seeking: bool,
}

impl LayerImage {
    fn raw_playhead(&self, clock_sec: f64) -> f64 {
        self.paused.unwrap_or(clock_sec * self.rate as f64 + self.offset_sec)
    }

    fn playhead(&self, clock_sec: f64) -> f64 {
        self.window.map(self.raw_playhead(clock_sec), self.duration_sec)
    }

    fn source(&self) -> MutexGuard<'_, ImageSource> {
        // A panic mid-upload leaves nothing half-written that matters here.
        self.source.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The same stream at the same playhead, for a [`LayerFade`] to play out.
    fn handed_on(&self) -> Self {
        Self {
            layer_id: self.layer_id.clone(),
            path: self.path.clone(),
            source: Arc::clone(&self.source),
            target: None, // what a row plays is the incoming clip
            feed: self.feed.clone(),
            ..*self
        }
    }

    /// Perf-monitor PM1 GPU-MB inventory.
    pub fn gpu_bytes(&self) -> u64 {
        // A feed's target belongs to the feed, whoever reads it.
        if self.feed.is_some() {
            return 0;
        }
        self.source().gpu_bytes()
    }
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
    how: Integrate,
    acc: f64,
    /// The clock at the last tick; `None` until the first, which starts `acc` at the
    /// closed form value × clock (what a scene file's constant dial integrates to,
    /// and what `time × speed` showed: switching a shader to `i_param` doesn't jump).
    last: Option<f64>,
}

impl Integrator {
    /// Carries the integral of the same layer + dial on the same clock from the plan
    /// this one follows ([`Carry::Replace`], and [`Carry::Mirror`]: pull and the
    /// rebuild after TAKE copy it with the transport).
    fn new(layer_id: &str, param: &str, how: Integrate, prev: Option<&PassPlan>) -> Self {
        let carried = prev
            .and_then(|p| p.integrators.iter().find(|i| i.layer_id == layer_id && i.param == param))
            .filter(|i| i.how.clock == how.clock);
        Self {
            layer_id: layer_id.to_string(),
            param: param.to_string(),
            how,
            acc: carried.map_or(0.0, |i| i.acc),
            last: carried.and_then(|i| i.last),
        }
    }

    fn clock(&self, ctx: &FrameContext) -> f64 {
        match self.how.clock {
            IntegrateClock::Seconds => ctx.elapsed_sec as f64,
            IntegrateClock::Bars => ctx.bar_time() as f64,
        }
    }

    fn step(&mut self, value: f64, clock: f64) {
        match self.last {
            None => self.acc = value * clock,
            Some(last) => self.acc += value * (clock - last),
        }
        self.last = Some(clock);
    }

    /// What `i_param` reads: modulo `wrap` when the dial declares one.
    fn shader_value(&self) -> f32 {
        match self.how.wrap {
            Some(w) => self.acc.rem_euclid(w) as f32,
            None => self.acc as f32,
        }
    }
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

impl LayerMemory {
    fn same_memory(&self, other: &LayerMemory) -> bool {
        self.layer_id == other.layer_id
            && self.effect == other.effect
            && self.shape == other.shape
            && self.rect == other.rect
            && self.canvas == other.canvas
    }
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
    /// This frame (last tick): the tick runs (the layer draws, the leg renders, `dt`
    /// > 0, K8/K10), through this pass (index into `layer_passes`: the layer's first
    /// drawing region, lowest `region_index`); the age it sees (`slots_age()`).
    drawn: bool,
    run: bool,
    tick_pass: Option<usize>,
    age: u32,
}

impl LayerSlots {
    fn same_slots(&self, layer_id: &str, effect: &str) -> bool {
        self.layer_id == layer_id && self.effect == effect
    }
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

impl LayerBake {
    /// Takes `want` once it has landed. True when `shown` changed (rebind the passes).
    fn adopt(&mut self) -> bool {
        if self.want.is_done() && !self.shown.as_ref().is_some_and(|s| Arc::ptr_eq(s, &self.want)) {
            self.shown = Some(Arc::clone(&self.want));
            return true;
        }
        false
    }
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
    /// Transport seconds the last tick advanced, clamped (K8): `state.dt`.
    dt: f32,
    /// `--still`'s memory diagnosis is running: the update marks NaN/Inf (K14).
    pub diagnose_memory: bool,
    pub picks: Vec<PickGroup>,
    pub clear_color: wgpu::Color,
    /// C5 image inputs, one per layer that opened one. Owned by the plan
    /// so they travel through the promote pointer swap with it.
    pub images: Vec<LayerImage>,
    /// Non-fatal build problems (an image that failed to open: that layer
    /// draws nothing, the rest of the plan plays). Surfaced by `Core` in the
    /// apply reply + `hot_reload`.
    pub warnings: Vec<String>,
    /// This plan's leg transport time at the last tick — the C5 playhead
    /// clock (× each layer's rate).
    clock_sec: f64,
    /// The clock at which this plan's `time` uniform reads 0: 0 on a leg (the
    /// transport's own time), the moment a feed's piece starts to show
    /// ([`Self::take_over`]).
    time_origin_sec: f64,
    /// A piece that took over is held at its start (clips paused at their in
    /// point, `time` at 0) until its entering fade reaches this mix.
    held_until: Option<f32>,
    /// Every clip a drawing pass samples shows its playhead frame (last
    /// tick). Promote waits on this so a TAKE never projects a stale or
    /// unbound clip frame.
    clips_ready: bool,
    /// Per-plan uniform buffer: slot 0 = FrameState, slot `1 + k` = pass
    /// k's LayerParams, each slot `uniform_stride` bytes (the device's
    /// uniform offset alignment). Per plan (§5.6 full-control-switch): the
    /// two legs tick with *different* contexts (own transport speed, own
    /// audioListen), and the buffer travels with the plan through the
    /// promote pointer swap (the bind groups reference it). Filled CPU-side
    /// in `uniform_bytes` and uploaded with **one** `write_buffer` per
    /// rendered tick — wgpu-core allocates a staging buffer per
    /// `write_buffer` call, so per-pass writes cost O(passes) allocations.
    uniforms: wgpu::Buffer,
    uniform_bytes: Vec<u8>,
    uniform_stride: usize,
    /// Per image: does any pass that samples it draw this frame? Computed
    /// once per tick, read by `encode_uploads`.
    drawn: Vec<bool>,
    /// A drawing pass samples a video clip (as of the last tick).
    draws_clips: bool,
    /// The last tick wrote `uniform_bytes` + uploaded them (`upload` was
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
}

/// One entry of a plan's flat run order: a stage or a layer's own effect.
struct RunLayer {
    spec: LayerSpec,
    /// A stage: the layer or stage that reads its output.
    feeds: Option<String>,
    /// Its `image` is the previous entry's output, whatever its params say.
    fed: bool,
}

fn run_order(scene: &SceneFile) -> Vec<RunLayer> {
    let mut out = Vec::new();
    for layer in &scene.layers {
        for (k, stage) in layer.stages.iter().enumerate() {
            out.push(RunLayer {
                spec: layer.stage_as_layer(stage),
                feeds: Some(layer.stages.get(k + 1).map_or(&layer.id, |next| &next.id).clone()),
                fed: k > 0,
            });
        }
        out.push(RunLayer { spec: layer.clone(), feeds: None, fed: !layer.stages.is_empty() });
    }
    out
}

/// The pixels of a stage's box, a pixel wider each way for the linear filter of
/// whoever samples its edge.
fn box_scissor(box_uv: [f32; 4], (cw, ch): (u32, u32)) -> [u32; 4] {
    let axis = |lo: f32, hi: f32, px: u32| {
        let a = ((lo * px as f32).floor() - 1.0).clamp(0.0, px as f32) as u32;
        let b = ((hi * px as f32).ceil() + 1.0).clamp(0.0, px as f32) as u32;
        (a, b.saturating_sub(a))
    };
    let (x, w) = axis(box_uv[0], box_uv[2], cw);
    let (y, h) = axis(box_uv[1], box_uv[3], ch);
    [x, y, w, h]
}

/// A `clip.energy` param and the clip on its target (`None` = nothing plays
/// there, the param reads 0).
struct PlanFollow {
    follow: crate::drivers::ClipFollow,
    source: Option<(usize, Arc<crate::clip_envelope::ClipEnvelope>)>,
}

/// Pass `k` of `count` in one timed span: the first begins it, the last ends it, the
/// ones between carry no writes (wgpu refuses writes with neither index set).
fn span_writes<'a>(
    writes: Option<&wgpu::RenderPassTimestampWrites<'a>>,
    k: usize,
    count: usize,
) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
    let w = writes?;
    let begin = w.beginning_of_pass_write_index.filter(|_| k == 0);
    let end = w.end_of_pass_write_index.filter(|_| k + 1 == count);
    (begin.is_some() || end.is_some()).then_some(wgpu::RenderPassTimestampWrites {
        query_set: w.query_set,
        beginning_of_pass_write_index: begin,
        end_of_pass_write_index: end,
    })
}

/// A memory's front texture, read back (blocking): `(width, height, texels)`.
fn read_memory(gpu: &GpuContext, mem: &Memory) -> (u32, u32, Vec<[f32; 4]>) {
    let (w, h) = mem.size();
    let row = (w as usize * 8).div_ceil(256) * 256;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("memory readback"),
        size: (row * h as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("memory readback") });
    encoder.copy_texture_to_buffer(
        mem.texture(mem.front).as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row as u32), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let bytes = slice.get_mapped_range().expect("buffer is mapped").to_vec();
    buffer.unmap();
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h as usize {
        for t in bytes[y * row..y * row + w as usize * 8].chunks_exact(8) {
            texels.push(std::array::from_fn(|c| half::f16::from_le_bytes([t[2 * c], t[2 * c + 1]]).to_f32()));
        }
    }
    (w, h, texels)
}

/// K8: the most transport time one frame's memory update may step (a hitch, a seek).
const MAX_MEMORY_DT: f64 = 1.0 / 15.0;

/// What a selector is exactly aimed at, as the deck names it.
fn deck_target(select: &crate::scene::SelectorSpec) -> Option<String> {
    if select.canvas {
        return Some(CANVAS_TARGET.to_string());
    }
    match (&select.region, &select.group) {
        (Some(region), _) => Some(region.clone()),
        (None, Some(group)) if select.merge => Some(format!("group:{group}")),
        _ => None,
    }
}

/// Wire each `clip.energy` param to the clip its target plays. A target the
/// pack doesn't have is a mistake worth a warning; one that just isn't playing
/// a clip right now is normal (the operator stopped it).
fn plan_follows(passes: &[LayerPass], images: &[LayerImage], pack: &LoadedPack, warnings: &mut Vec<String>) -> Vec<PlanFollow> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for pass in passes {
        // Every region of a layer holds the same driver: one entry per layer.
        if !seen.insert(pass.layer_id.as_str()) {
            continue;
        }
        for follow in pass.scalars.iter().filter_map(ScalarValue::clip_follow) {
            let known = match follow.target.strip_prefix("group:") {
                Some(group) => pack.group_to_slices.contains_key(group),
                None => pack.manifest.regions.iter().any(|r| r.id == follow.target),
            };
            if !known {
                warnings.push(format!(
                    "layer {:?}: clip.energy target {:?} isn't a region or group of this pack, it reads 0",
                    pass.layer_id, follow.target
                ));
            }
            let source = images
                .iter()
                .position(|i| i.target.as_deref() == Some(follow.target.as_str()) && i.source().is_clip())
                .map(|i| (i, crate::clip_envelope::envelope_for(&images[i].path)));
            out.push(PlanFollow { follow: follow.clone(), source });
        }
    }
    out
}

/// Byte stride between uniform slots: the larger of the two structs,
/// rounded up to the device's `min_uniform_buffer_offset_alignment`.
fn uniform_stride(gpu: &GpuContext) -> usize {
    let align = gpu.device.limits().min_uniform_buffer_offset_alignment.max(16) as usize;
    let size = std::mem::size_of::<LayerParamsGpu>().max(std::mem::size_of::<FrameStateGpu>());
    size.div_ceil(align) * align
}

fn write_slot(bytes: &mut [u8], slot: usize, stride: usize, data: &[u8]) {
    let at = slot * stride;
    bytes[at..at + data.len()].copy_from_slice(data);
}

fn slot_binding(buffer: &wgpu::Buffer, slot: usize, stride: usize, size: usize) -> wgpu::BufferBinding<'_> {
    wgpu::BufferBinding {
        buffer,
        offset: (slot * stride) as u64,
        size: wgpu::BufferSize::new(size as u64),
    }
}

impl PassPlan {
    /// Build a fresh plan. `gpu` is `&mut` because new user-authored effects
    /// trigger pipeline compilation into the cache.
    ///
    /// On error the caller keeps the previous plan rendering (§3.6
    /// swap-on-success); see `main.rs::rebuild_plan`.
    ///
    /// `scene_dir` resolves the relative clip paths of C5 `image` params;
    /// `carry` says what the plan inherits from its predecessor (clip
    /// streams + playhead continuity — see [`Carry`]).
    pub fn build(
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        scene: &SceneFile,
        registry: &EffectRegistry,
        scene_dir: &Path,
        carry: Carry<'_>,
    ) -> Result<Self> {
        Self::build_inner(gpu, pack, scene, registry, scene_dir, carry, None)
    }

    /// A [`Carry::Fresh`] build whose images [`fresh_image_jobs`] listed and the
    /// caller has opened already, in the same order.
    pub fn build_opened(
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        scene: &SceneFile,
        registry: &EffectRegistry,
        scene_dir: &Path,
        opened: Vec<(usize, Result<ImageSource>)>,
    ) -> Result<Self> {
        Self::build_inner(gpu, pack, scene, registry, scene_dir, Carry::Fresh, Some(opened))
    }

    fn build_inner(
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        scene: &SceneFile,
        registry: &EffectRegistry,
        scene_dir: &Path,
        carry: Carry<'_>,
        opened: Option<Vec<(usize, Result<ImageSource>)>>,
    ) -> Result<Self> {
        let clock_sec = carry.plan().map_or(0.0, |p| p.clock_sec);
        // Before any bind group exists: they capture the surface textures' views.
        // A changed photo or depth map re-bakes (inline here, on a worker in `Core`).
        gpu.ensure_surface_bundle(pack);
        let mut sdf_shapes: Vec<Vec<u32>> = Vec::new();
        let mut passes: Vec<LayerPass> = Vec::new();
        let mut picks: Vec<PickGroup> = Vec::new();
        let mut integrators: Vec<Integrator> = Vec::new();
        let mut memories: Vec<LayerMemory> = Vec::new();
        let mut slot_sets: Vec<LayerSlots> = Vec::new();
        let mut bakes: Vec<LayerBake> = Vec::new();
        let mut images: Vec<LayerImage> = Vec::new();
        let mut warnings: Vec<String> = Vec::new();

        // One uniform buffer for the whole plan (see `uniforms`), sized up
        // front: slot 0 + one slot per resolved region.
        let uniform_stride = uniform_stride(gpu);
        let run = run_order(scene);
        let mut pass_count = 0usize;
        for entry in &run {
            let regions = resolve_selector(&entry.spec.select, pack)?.len();
            pass_count += if entry.feeds.is_some() { regions.min(1) } else { regions };
        }
        let mut uniform_bytes = vec![0u8; uniform_stride * (pass_count + 1)];
        write_slot(
            &mut uniform_bytes,
            0,
            uniform_stride,
            bytemuck::bytes_of(&FrameStateGpu::zeroed(gpu.composite_width, gpu.composite_height)),
        );
        let uniforms = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plan uniforms"),
            size: uniform_bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // C5 — every image this plan opens afresh, opened up front and in
        // parallel (per layer index; the loop below takes them in order,
        // so warnings stay deterministic).
        let mut opened: Vec<Option<Result<ImageSource>>> = match opened {
            None => open_new_images(gpu, scene, pack, registry, scene_dir, carry, clock_sec),
            Some(done) => {
                let mut slots: Vec<_> = run.iter().map(|_| None).collect();
                for (bi, r) in done {
                    slots[bi] = Some(r);
                }
                slots
            }
        };

        let canvas = (gpu.composite_width, gpu.composite_height);
        // What the previous run entry rendered into, for the entry it feeds.
        let mut stage_input: Option<usize> = None;
        for (bi, entry) in run.iter().enumerate() {
            let layer = &entry.spec;
            let def = resolve_effect_def(layer, registry)?;
            let (pipeline_key, effect_id) = ensure_pipeline(gpu, &def)?;
            let bounds = def.bounds;
            let resolved = LayerEffect::from_params(def, &layer.params)
                .map_err(|e| anyhow!("layer {:?}: {e:#}", layer.id))?;

            let scalar_names: Vec<String> = resolved
                .def
                .inputs
                .iter()
                .filter_map(|i| match i {
                    crate::effects::InputSlot::Scalar { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .collect();
            // D1: this layer's integrated dials, one integrator each, shared by its passes.
            let integrated: Vec<(usize, usize)> = resolved
                .def
                .inputs
                .iter()
                .filter(|i| matches!(i, crate::effects::InputSlot::Scalar { .. }))
                .enumerate()
                .filter_map(|(k, i)| match i {
                    crate::effects::InputSlot::Scalar { name, meta, .. } => meta.integrate.map(|how| (k, name, how)),
                    _ => None,
                })
                .map(|(k, name, how)| {
                    integrators.push(Integrator::new(&layer.id, name, how, carry.plan()));
                    (k, integrators.len() - 1)
                })
                .collect();

            let mut slices = resolve_selector(&layer.select, pack)?;
            let mut target_shape = slices.clone();
            target_shape.sort_unstable();
            target_shape.dedup();
            // G4: `merge` on one member is a no-op — it keeps its own frame. A stage
            // is always one surface: it renders once, over the layer's whole box.
            let is_stage = entry.feeds.is_some();
            let merged = ((layer.select.merge || is_stage) && slices.len() > 1).then(|| merged_surface(pack, &slices));
            if is_stage {
                slices.truncate(1);
            }
            // `canvas`: one surface, the whole frame (its stages render over all of it too).
            let canvas_surface = layer.select.canvas.then(canvas_surface);
            let is_canvas = layer.select.canvas && !is_stage;
            let sibling_count = slices.len() as u32;

            // C5 — open the layer's image once; every resolved region
            // samples the same texture, each placed in its own box. A bad
            // clip is a warning, never a plan failure. A clip the
            // predecessor already plays keeps its position (and, on the same
            // leg, its very stream — see `Carry`).
            let fed_by = stage_input.take().filter(|_| entry.fed);
            let image_param = if fed_by.is_some() { None } else { layer_image(&resolved, pack, &layer.id) };
            // A feed's target: the `stage:` pattern one level up, shared by every
            // reader on either leg, and always the whole canvas.
            let feed_image = image_param.as_ref().and_then(|p| p.feed.as_ref()).map(|name| {
                images.push(LayerImage {
                    layer_id: layer.id.clone(),
                    path: PathBuf::from(format!("feed:{name}")),
                    source: gpu.feed_target(name),
                    rate: 1.0,
                    offset_sec: 0.0,
                    window: ClipWindow::FULL,
                    duration_sec: 0.0,
                    step_sec: 0.0,
                    current: true,
                    target: None,
                    feed: Some(name.clone()),
                    paused: None,
                    seeking: false,
                });
                (images.len() - 1, ImagePlace::canvas_stretch(), ImageEncoding::Premultiplied, canvas)
            });
            let image = image_param.as_ref().filter(|p| p.feed.is_none()).and_then(|param| {
                let path = scene_dir.join(&param.clip);
                let (prev, offset_sec, raw_playhead) =
                    image_target(carry, &layer.id, &path, param, clock_sec);
                let source = match (carry, prev) {
                    (Carry::Replace(_), Some(i)) => Ok(Arc::clone(&i.source)),
                    _ => opened[bi]
                        .take()
                        .unwrap_or_else(|| ImageSource::open(gpu, &path, raw_playhead, param.window))
                        .map(|s| Arc::new(Mutex::new(s))),
                };
                match source {
                    Ok(source) => {
                        let (encoding, size, duration_sec, current) = {
                            let s = source.lock().unwrap_or_else(|e| e.into_inner());
                            let duration_sec = s.clip_timing().map_or(0.0, |(_, _, d)| d);
                            let playhead = param.window.map(raw_playhead, duration_sec);
                            (s.encoding(), s.size(), duration_sec, s.is_current(playhead, 0.0, param.window))
                        };
                        images.push(LayerImage {
                            layer_id: layer.id.clone(),
                            path,
                            source,
                            rate: param.rate,
                            offset_sec,
                            window: param.window,
                            duration_sec,
                            step_sec: prev.map_or(0.0, |i| i.step_sec),
                            current,
                            target: deck_target(&layer.select),
                            feed: None,
                            // A pause holds across any rebuild or TAKE (the same
                            // file on the same layer); `raw_playhead` is its frame.
                            paused: prev.and_then(|i| i.paused).map(|_| raw_playhead),
                            seeking: false,
                        });
                        Some((images.len() - 1, param.place, encoding, size))
                    }
                    Err(e) => {
                        warnings.push(format!(
                            "layer {:?}: image {:?} not loaded, layer draws nothing: {e:#}",
                            layer.id, param.clip
                        ));
                        None
                    }
                }
            });
            // A stage's output is a canvas-sized picture in canvas uv: it lands
            // exactly where the stage drew it.
            let image = match fed_by {
                Some(i) => Some((i, ImagePlace::canvas_stretch(), ImageEncoding::Premultiplied, canvas)),
                None => feed_image.or(image),
            };
            // Where a stage renders: handed on from the plan it replaces, so an edit
            // reallocates nothing.
            let stage_output = entry.feeds.as_ref().map(|reader| {
                let path = PathBuf::from(format!("stage:{}", layer.id));
                let prev = match carry {
                    Carry::Replace(p) => p
                        .images
                        .iter()
                        .find(|i| i.layer_id == *reader && i.path == path && i.source().size() == canvas),
                    _ => None,
                };
                let source = prev.map_or_else(
                    || Arc::new(Mutex::new(ImageSource::stage_output(gpu))),
                    |i| Arc::clone(&i.source),
                );
                images.push(LayerImage {
                    layer_id: reader.clone(),
                    path,
                    source,
                    rate: 1.0,
                    offset_sec: 0.0,
                    window: ClipWindow::FULL,
                    duration_sec: 0.0,
                    step_sec: 0.0,
                    current: true,
                    target: None,
                    feed: None,
                    paused: None,
                    seeking: false,
                });
                images.len() - 1
            });
            stage_input = stage_output;

            // §5.2 pick — one group per picked layer. Members start
            // inactive; the first tick() runs the initial pick.
            let pick_group = match layer.select.pick.as_ref().filter(|_| !is_stage) {
                Some(pick) => {
                    let rate = match pick.mode {
                        PickMode::RandomEach => {
                            // rate presence is enforced at scene parse.
                            let raw = pick.rate.as_ref().ok_or_else(|| {
                                anyhow!("layer {:?}: pick.rate missing", layer.id)
                            })?;
                            Some(PickRate::parse(raw).map_err(|e| {
                                anyhow!("layer {:?}: {e:#}", layer.id)
                            })?)
                        }
                        PickMode::RandomStatic => None,
                    };
                    picks.push(PickGroup {
                        layer_id: layer.id.clone(),
                        pick_seed: fnv1a(&layer.id),
                        rate,
                        pass_indices: Vec::new(),
                        last_cycle: None,
                    });
                    Some(picks.len() - 1)
                }
                None => None,
            };

            // K4: the layer's memory covers the union of its regions' boxes (a canvas,
            // merged layer or stage: its one surface's), a texel wider each way.
            let surface_box = |slice: u32| canvas_surface.or(merged).map_or_else(|| pack.geoms[slice as usize].region_box_uv(), |(_, b)| b);
            let union = slices.iter().map(|&s| surface_box(s)).fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |a, b| {
                [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
            });
            let memory_index = if resolved.def.memory {
                let shape = resolved.def.memory_shape;
                memory::memory_rect(union, canvas, shape.divisor()).map(|rect| {
                    let mut lm = LayerMemory {
                        layer_id: layer.id.clone(),
                        effect: resolved.def.name.clone(),
                        shape,
                        rect,
                        canvas,
                        box_uv: memory::rect_uv(rect, canvas),
                        memory: None,
                        bound_front: 0,
                        drawn: false,
                        run: false,
                        age: 0,
                    };
                    // Only the same leg's rebuild hands a memory on (K9, K10).
                    if let Carry::Replace(prev) = carry {
                        if let Some(old) = prev.memories.iter().find(|m| m.same_memory(&lm)) {
                            lm.memory = old.memory.clone();
                        }
                    }
                    memories.push(lm);
                    memories.len() - 1
                })
            } else {
                None
            };
            // K12: the layer's slots, carried by the same leg's rebuild (K9, K10).
            let slots_index = resolved.def.slots.then(|| {
                let carried = match carry {
                    Carry::Replace(prev) => prev
                        .slot_sets
                        .iter()
                        .find(|s| s.same_slots(&layer.id, &resolved.def.name))
                        .map(|s| Arc::clone(&s.slots)),
                    _ => None,
                };
                slot_sets.push(LayerSlots {
                    layer_id: layer.id.clone(),
                    effect: resolved.def.name.clone(),
                    slots: carried.unwrap_or_else(|| Arc::new(Slots::new(gpu, &layer.id))),
                    bound_front: 0,
                    drawn: false,
                    run: false,
                    tick_pass: None,
                    age: 0,
                });
                slot_sets.len() - 1
            });
            // Slots (and a carried memory) bind once the plan is built (`rebind`).
            let pass_textures = PassTextures::default();
            // P1–P3: the layer's bake covers the same box, once for the whole target (its
            // identity, its distance field), shared through the engine's bakes. The very
            // rect of the memory (same divisor, so whole memory texels): `layer_box` is one
            // box for `sample_feedback` and `sample_prepared` alike.
            let bake_rect = memory::memory_rect(union, canvas, resolved.def.memory_shape.divisor());
            let bake_index = match (resolved.def.prepare, bake_rect) {
                (true, Some(rect)) => gpu.pipeline_cache.get(&pipeline_key).and_then(|p| p.prepare.clone()).map(|pipeline| {
                    let identity = if let Some((identity, _)) = canvas_surface {
                        identity
                    } else if target_shape.len() > 1 {
                        merged_surface(pack, &target_shape).0
                    } else {
                        let s = target_shape[0] as usize;
                        RegionIdentity {
                            region_seed: seed01(&pack.manifest.regions[s].id),
                            region_index: 0,
                            region_count: 1,
                            centroid_uv: pack.geoms[s].centroid_uv,
                            bbox_uv: pack.geoms[s].bbox_uv,
                        }
                    };
                    let g: &GpuContext = gpu;
                    let key = BakeKey {
                        pipeline_key: pipeline_key.clone(),
                        rect,
                        canvas,
                        shape: target_shape.clone(),
                        whole_canvas: layer.select.canvas,
                        pack: pack.pack_dir.clone(),
                        surface: g.bake_surface_version(),
                    };
                    let label = format!("{} ({})", layer.id, resolved.def.name);
                    let want = g.bakes.get_or_make(g, key.clone(), &pipeline, identity, &label);
                    // What this layer showed before keeps drawing until `want` lands (P2).
                    let shown = if want.is_done() {
                        Some(Arc::clone(&want))
                    } else {
                        carry
                            .plan()
                            .and_then(|p| {
                                p.bakes.iter().find(|b| {
                                    b.layer_id == layer.id && b.effect == resolved.def.name && b.key.rect == rect && b.key.canvas == canvas
                                })
                            })
                            .and_then(|b| b.shown.clone())
                    };
                    if !sdf_shapes.contains(&target_shape) {
                        sdf_shapes.push(target_shape.clone());
                    }
                    bakes.push(LayerBake {
                        layer_id: layer.id.clone(),
                        effect: resolved.def.name.clone(),
                        key,
                        identity,
                        label,
                        want,
                        shown,
                    });
                    bakes.len() - 1
                }),
                _ => None,
            };

            for (region_index, slice) in slices.iter().copied().enumerate() {
                let z = pack.manifest.regions[slice as usize].z;
                let geom = pack.geoms[slice as usize];
                let (identity, region_box) = canvas_surface.or(merged).unwrap_or_else(|| {
                    let identity = RegionIdentity {
                        region_seed: seed01(&pack.manifest.regions[slice as usize].id),
                        region_index: region_index as u32,
                        region_count: sibling_count,
                        centroid_uv: geom.centroid_uv,
                        bbox_uv: geom.bbox_uv,
                    };
                    (identity, geom.region_box_uv())
                });
                let scissor = match bounds {
                    _ if is_canvas => None,
                    _ if is_stage => Some(box_scissor(region_box, canvas)),
                    Bounds::Region => Some(region_scissor(
                        geom.support_uv,
                        (pack.atlas_width, pack.atlas_height),
                        canvas,
                    )),
                    Bounds::Canvas => None,
                };
                let pass_image = image.map(|(i, place, encoding, size)| {
                    (i, image_box(place, region_box, identity.bbox_uv, size, canvas), encoding)
                });
                let group = layer.select.group.clone();
                // A stage's mask is the one-slice white one, and so is a canvas layer's.
                let draw_slice = if is_stage || is_canvas { 0 } else { pack.feather.draw_slice(group.as_deref(), slice) };
                let mut initial = LayerParamsGpu::build(
                    draw_slice,
                    effect_id,
                    &identity,
                    &vec![0.0; resolved.scalars.len()],
                    &resolved.colors,
                );
                if let Some((i, b, enc)) = pass_image {
                    if images[i].current {
                        initial = initial.with_image(b, enc);
                    }
                }
                let slot = passes.len() + 1;
                write_slot(&mut uniform_bytes, slot, uniform_stride, bytemuck::bytes_of(&initial));
                let source = image.map(|(i, ..)| images[i].source());
                let label = format!("layer bg [{} slice {}]", layer.id, slice);
                let frame_binding = slot_binding(&uniforms, 0, uniform_stride, std::mem::size_of::<FrameStateGpu>());
                let params_binding = slot_binding(&uniforms, slot, uniform_stride, std::mem::size_of::<LayerParamsGpu>());
                let bind_group = if is_stage {
                    stage_bind_group(gpu, &label, frame_binding, params_binding, source.as_ref().map(|s| s.view()), pass_textures)
                } else if is_canvas {
                    canvas_bind_group(
                        gpu,
                        &label,
                        frame_binding,
                        params_binding,
                        source.as_ref().map(|s| s.view()),
                        None,
                        pass_textures,
                    )
                } else {
                    layer_bind_group(
                        gpu,
                        &label,
                        frame_binding,
                        params_binding,
                        source.as_ref().map(|s| s.view()),
                        None,
                        pass_textures,
                    )
                };
                drop(source);
                let sdf_shape = if is_stage || is_canvas || merged.is_some() { target_shape.clone() } else { vec![slice] };
                let update_scissor = memory_index.map_or([0; 4], |m| {
                    let draw = if is_canvas { [0, 0, canvas.0, canvas.1] } else { box_scissor(region_box, canvas) };
                    memory::scissor_in(memories[m].rect, draw, memories[m].shape.divisor())
                });
                if !sdf_shapes.contains(&sdf_shape) {
                    sdf_shapes.push(sdf_shape.clone());
                }

                passes.push(LayerPass {
                    layer_id: layer.id.clone(),
                    pipeline_key: pipeline_key.clone(),
                    effect_id,
                    slice: draw_slice,
                    region_slice: slice,
                    group,
                    canvas: is_canvas,
                    // Calibration over everything, so it isn't hidden under a region.
                    z: if is_stage { i32::MIN } else if is_canvas { i32::MAX } else { z },
                    scalars: resolved.scalars.clone(),
                    scalar_names: scalar_names.clone(),
                    integrated: integrated.clone(),
                    colors: resolved.colors.clone(),
                    sibling_count,
                    identity,
                    pick_group,
                    // Picked passes start dark until the first tick() picks.
                    active: pick_group.is_none(),
                    stage: stage_output,
                    opacity: 1.0,
                    wall: 0.0,
                    image: pass_image,
                    fade: None,
                    sdf_shape,
                    scissor,
                    memory: memory_index,
                    update_scissor,
                    bake: bake_index,
                    memory_read: None,
                    slots: slots_index,
                    slots_alt: None,
                    slot,
                    bind_group,
                });
            }
        }

        // Stable z-order; layer order breaks ties.
        passes.sort_by(|a, b| a.z.cmp(&b.z));

        // Pick groups address passes by post-sort index. The stable sort
        // keeps member order deterministic, which the pick hash relies on.
        for (i, pass) in passes.iter().enumerate() {
            if let Some(g) = pass.pick_group {
                picks[g].pass_indices.push(i);
            }
        }

        // Build-time upload of every slot's initial contents (one staging
        // buffer); per-frame ticks then rewrite only what draws.
        gpu.queue.write_buffer(&uniforms, 0, &uniform_bytes);
        gpu.request_region_sdf(pack, sdf_shapes);
        let drawn = vec![false; images.len()];
        let clip_follows = plan_follows(&passes, &images, pack, &mut warnings);
        let mut plan = Self {
            layer_passes: passes,
            integrators,
            memories,
            slot_sets,
            bakes,
            dt: 0.0,
            diagnose_memory: carry.plan().is_some_and(|p| p.diagnose_memory),
            picks,
            clear_color: wgpu::Color::BLACK,
            images,
            warnings,
            clock_sec,
            time_origin_sec: 0.0,
            held_until: None,
            clips_ready: true,
            draws_clips: false,
            uniforms_fresh: false,
            clip_follows,
            fades: Vec::new(),
            retiring: Vec::new(),
            leaving: None,
            scene: scene.clone(),
            stages_only: false,
            drawn,
            uniforms,
            uniform_bytes,
            uniform_stride,
        };
        // A carried memory binds from the start (a new one on its first draw), and so
        // do the slots (made with the plan or carried).
        for m in 0..plan.memories.len() {
            if let Some(mem) = plan.memories[m].memory.clone() {
                plan.memories[m].bound_front = memory::lock(&mem).front;
            }
        }
        for ls in &mut plan.slot_sets {
            ls.bound_front = ls.slots.state().front;
        }
        for k in 0..plan.layer_passes.len() {
            let pass = &plan.layer_passes[k];
            if pass.slots.is_some() || pass.memory.is_some_and(|m| plan.memories[m].memory.is_some()) {
                plan.rebind(gpu, k);
            }
        }
        // So does a bake that has landed (or the one carried while it re-bakes).
        for b in 0..plan.bakes.len() {
            if plan.bakes[b].shown.is_some() {
                plan.rebind_bake(gpu, b);
            }
        }
        Ok(plan)
    }

    /// An edge-fade bake landed: draw from its slices, and if the atlas grew
    /// re-point the bind groups at the new texture. No rebuild, so nothing a
    /// plan is playing is touched, and members stay as they were until TAKE.
    pub fn feather_landed(&mut self, gpu: &GpuContext, pack: &LoadedPack, atlas_grew: bool) {
        for k in 0..self.layer_passes.len() {
            let pass = &mut self.layer_passes[k];
            if pass.stage.is_some() || pass.canvas {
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
        let pass = &mut self.layer_passes[k];
        pass.bind_group = main;
        pass.memory_read = read;
        pass.slots_alt = alt;
    }

    /// Every pass of one bake, rebound.
    fn rebind_bake(&mut self, gpu: &GpuContext, b: usize) {
        for k in 0..self.layer_passes.len() {
            if self.layer_passes[k].bake == Some(b) {
                self.rebind(gpu, k);
            }
        }
    }

    /// shader-memory P2/P3, at the top of every tick: a surface that moved since the
    /// bakes were keyed re-keys them (the old result keeps drawing), and a bake that
    /// has landed is taken (its passes rebound). A layer still without one doesn't draw
    /// (`tick` holds its fader at 0) and a new layer's fade-in waits for it.
    fn tick_bakes(&mut self, gpu: &GpuContext) {
        if self.bakes.is_empty() {
            return;
        }
        let version = gpu.bake_surface_version();
        for b in 0..self.bakes.len() {
            let lb = &mut self.bakes[b];
            if lb.key.surface != version {
                lb.key.surface = version;
                let pipeline = lb.want.pipeline().clone();
                lb.want = gpu.bakes.get_or_make(gpu, lb.key.clone(), &pipeline, lb.identity, &lb.label);
            }
            if lb.adopt() {
                self.rebind_bake(gpu, b);
            }
        }
    }

    /// [`Self::tick_bakes`] outside a frame, retiring plans included (`--still` blocks
    /// on the bakes between two of these).
    pub fn refresh_bakes(&mut self, gpu: &GpuContext) {
        self.tick_bakes(gpu);
        for r in &mut self.retiring {
            r.plan.refresh_bakes(gpu);
        }
    }

    /// Why a layer of this plan still has no bake to draw: its bake was refused (P2).
    pub fn bake_refusals(&self) -> Vec<String> {
        let own = self.bakes.iter().filter(|b| b.shown.is_none()).filter_map(|b| b.want.refused());
        let retiring = self.retiring.iter().flat_map(|r| r.plan.bake_refusals());
        own.chain(retiring).collect()
    }

    /// Every pass of one memory, rebound.
    fn rebind_memory(&mut self, gpu: &GpuContext, m: usize) {
        for k in 0..self.layer_passes.len() {
            if self.layer_passes[k].memory == Some(m) {
                self.rebind(gpu, k);
            }
        }
    }

    fn bind_group_reading(
        &self,
        gpu: &GpuContext,
        pass: &LayerPass,
        feedback: Option<&wgpu::TextureView>,
        slots: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let stride = self.uniform_stride;
        let prepared = pass.bake.and_then(|b| self.bakes[b].shown.as_ref()).map(|b| b.view());
        let source = pass.image.map(|(i, ..)| self.images[i].source());
        let textures = PassTextures { feedback, prepared, slots };
        if pass.stage.is_some() {
            return stage_bind_group(
                gpu,
                &format!("layer bg [{} stage]", pass.layer_id),
                slot_binding(&self.uniforms, 0, stride, std::mem::size_of::<FrameStateGpu>()),
                slot_binding(&self.uniforms, pass.slot, stride, std::mem::size_of::<LayerParamsGpu>()),
                source.as_ref().map(|s| s.view()),
                textures,
            );
        }
        let from = pass
            .fade
            .and_then(|f| self.fades[f.slot].as_ref())
            .and_then(|f| f.outgoing.as_ref())
            .map(LayerImage::source);
        if pass.canvas {
            return canvas_bind_group(
                gpu,
                &format!("layer bg [{} canvas]", pass.layer_id),
                slot_binding(&self.uniforms, 0, stride, std::mem::size_of::<FrameStateGpu>()),
                slot_binding(&self.uniforms, pass.slot, stride, std::mem::size_of::<LayerParamsGpu>()),
                source.as_ref().map(|s| s.view()),
                from.as_ref().map(|s| s.view()),
                textures,
            );
        }
        layer_bind_group(
            gpu,
            &format!("layer bg [{} slice {}]", pass.layer_id, pass.slice),
            slot_binding(&self.uniforms, 0, stride, std::mem::size_of::<FrameStateGpu>()),
            slot_binding(&self.uniforms, pass.slot, stride, std::mem::size_of::<LayerParamsGpu>()),
            source.as_ref().map(|s| s.view()),
            from.as_ref().map(|s| s.view()),
            textures,
        )
    }

    /// Call on a plan about to replace `prev` on the same leg: every layer whose
    /// image changed fades over `spec` (a layer that gains or loses its image
    /// fades from or to nothing), a new layer fades in, a removed one fades out
    /// (a shader clip is its own layer, so this is what crossfades it with a
    /// clip), and whatever `prev` had fading on an unchanged layer goes on
    /// undisturbed, so editing a dial mid-fade changes nothing.
    pub fn begin_clip_fades(
        &mut self,
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        registry: &EffectRegistry,
        scene_dir: &Path,
        prev: &mut PassPlan,
        spec: ClipFadeSpec,
    ) {
        let mut layer_ids: Vec<String> = Vec::new();
        // A stage has no fade of its own: its output fades where it is read.
        for pass in self.layer_passes.iter().filter(|p| p.stage.is_none()) {
            if !layer_ids.contains(&pass.layer_id) {
                layer_ids.push(pass.layer_id.clone());
            }
        }
        for id in layer_ids {
            let incoming = self.images.iter().position(|i| i.layer_id == id);
            let previous = prev.images.iter().find(|i| i.layer_id == id);
            let running = prev.fades.iter().flatten().find(|f| f.layer_id == id);
            let unchanged = match (incoming, previous) {
                (Some(i), Some(p)) => self.images[i].path == p.path,
                (None, None) => true,
                _ => false,
            };
            // Who plays out: the running fade's outgoing clip when the layer
            // is unchanged, or when it still shows more than the clip it was
            // fading to (unless the operator just clicked back to that clip).
            let keep_outgoing = |r: &LayerFade| {
                r.mix < 0.5
                    && r.outgoing.as_ref().is_some_and(|o| {
                        incoming.is_none_or(|i| self.images[i].path != o.path)
                    })
            };
            let is_new = !prev.layer_passes.iter().any(|p| p.layer_id == id);
            let (fade, from_running) = if is_new || !unchanged && spec.seconds <= 0.0 {
                let enters = (is_new && spec.seconds > 0.0).then(|| LayerFade {
                    layer_id: id.clone(),
                    outgoing: None,
                    incoming,
                    seconds: spec.seconds,
                    mode: spec.mode,
                    started: None,
                    mix: 0.0,
                    drawn: true,
                    enters: true,
                });
                (enters, false)
            } else if unchanged {
                (running.map(|r| r.continued(incoming)), true)
            } else {
                let keep = running.is_some_and(keep_outgoing);
                let outgoing = if keep {
                    running.and_then(|r| r.outgoing.as_ref())
                } else {
                    previous
                };
                (
                    Some(LayerFade {
                        layer_id: id.clone(),
                        outgoing: outgoing.map(LayerImage::handed_on),
                        incoming,
                        seconds: spec.seconds,
                        mode: spec.mode,
                        started: None,
                        mix: 0.0,
                        drawn: true,
                        enters: false,
                    }),
                    keep,
                )
            };
            let Some(fade) = fade else { continue };
            // A clip without a frame yet would sample a zeroed texture (a
            // colour cast under HAP Q): it counts as nothing to fade from.
            let has_frame = fade.outgoing.as_ref().is_some_and(|o| o.source().has_frame());
            let slot = self.fades.len();
            self.fades.push(Some(fade));
            for k in 0..self.layer_passes.len() {
                if self.layer_passes[k].layer_id != id {
                    continue;
                }
                let region = self.layer_passes[k].region_slice;
                let before = prev.layer_passes.iter().find(|p| p.layer_id == id && p.region_slice == region);
                let from = before.and_then(|p| {
                    if from_running {
                        p.fade.and_then(|f| f.from)
                    } else {
                        p.image.map(|(_, place, encoding)| (place, encoding))
                    }
                });
                self.layer_passes[k].fade = Some(PassFade { slot, from: from.filter(|_| has_frame) });
                self.rebind(gpu, k);
            }
        }

        // Removed layers play out, on a plan of their own.
        self.retiring = std::mem::take(&mut prev.retiring);
        if spec.seconds <= 0.0 {
            return;
        }
        let drew = |id: &str| prev.layer_passes.iter().any(|p| p.layer_id == id && p.active && p.opacity > 0.0);
        let removed: Vec<LayerSpec> = prev
            .scene
            .layers
            .iter()
            .filter(|l| !self.scene.layers.iter().any(|n| n.id == l.id) && drew(&l.id))
            .cloned()
            .collect();
        // A layer that stays but left its stages fades from their output (the fade
        // above), so they keep rendering for its length.
        let stage_ids = |l: &LayerSpec| l.stages.iter().map(|s| s.id.clone()).collect::<Vec<_>>();
        let left_stages: Vec<LayerSpec> = prev
            .scene
            .layers
            .iter()
            .filter(|l| {
                !l.stages.is_empty()
                    && drew(&l.id)
                    && self.scene.layers.iter().any(|n| n.id == l.id && stage_ids(n) != stage_ids(l))
            })
            .cloned()
            .collect();
        for (layers, stages_only) in [(removed, false), (left_stages, true)] {
            if layers.is_empty() {
                continue;
            }
            let scene = SceneFile { layers, ..prev.scene.clone() };
            match PassPlan::build(gpu, pack, &scene, registry, scene_dir, Carry::Replace(prev)) {
                Ok(mut plan) => {
                    plan.stages_only = stages_only;
                    self.retiring.push(RetiringLayers {
                        plan: Box::new(plan),
                        overrides: None,
                        seconds: spec.seconds,
                        mode: spec.mode,
                        started: None,
                        mix: 0.0,
                        head_start: 0.0,
                    });
                }
                // Whatever stopped them building (their effect just went): they cut.
                Err(e) => log::warn!("removed layers won't fade out: {e:#}"),
            }
        }
    }

    /// `clip.transport`: pause / resume / seek the clip a layer plays, then read
    /// where it is. Runtime only: the scene keeps no pause. `pause` applies
    /// before `seek_sec` (clip seconds, clamped into the trim), so one call can
    /// park the clip on a frame. A seek holds the old frame up until the new one
    /// decodes. `None` when the layer plays no clip on this plan.
    pub fn clip_transport(&mut self, layer_id: &str, pause: Option<bool>, seek_sec: Option<f64>) -> Option<ClipTransport> {
        let clock = self.clock_sec;
        let mut out = None;
        for img in self.images.iter_mut().filter(|i| i.layer_id == layer_id && i.feed.is_none()) {
            let Some((fps, frames, duration)) = img.source().clip_timing() else { continue };
            match pause {
                Some(true) if img.paused.is_none() => img.paused = Some(img.raw_playhead(clock)),
                Some(false) => {
                    if let Some(raw) = img.paused.take() {
                        img.offset_sec = raw - clock * img.rate as f64;
                    }
                }
                _ => {}
            }
            if let Some(t) = seek_sec.filter(|t| t.is_finite()) {
                let w = img.window;
                let (a, b) = (w.start * duration, w.end * duration);
                // The raw playhead that shows `t`: a full clip passes it through,
                // a trim counts from its in point (a bounce's forward half).
                let raw = if w == ClipWindow::FULL { t.clamp(0.0, duration) } else { t.clamp(a, b) - a };
                match img.paused.as_mut() {
                    Some(p) => *p = raw,
                    None => img.offset_sec = raw - clock * img.rate as f64,
                }
                img.seeking = true;
            }
            let position = img.playhead(clock);
            out = Some(ClipTransport {
                position_sec: if duration > 0.0 { position.rem_euclid(duration) } else { 0.0 },
                duration_sec: duration,
                fps,
                frames,
                rate: img.rate,
                paused: img.paused.is_some(),
                window: img.window,
            });
        }
        out
    }

    /// Take over a feed's target from the plan playing there (`feeds.rs`): the
    /// whole of `old` moves into `retiring`, under the overrides it played with, and
    /// this plan's layers enter over `spec`, one pointer swap with no rebuild. `begin_clip_fades` is the same idea
    /// layer by layer, for two versions of one scene; here nothing is shared.
    /// `seconds` 0 is a cut, and `old` drops here. Holding off the fade until the
    /// new clips show a frame is the existing gate in [`Self::advance_clip_fades`].
    ///
    /// Starts the piece from its beginning when it starts to show (at the swap for a
    /// cut, when the entering fade reaches [`ClipFadeSpec::shows_from`] otherwise):
    /// every clip at its in point and `time` at 0. A plan cued long ago was built at
    /// clock 0 and would otherwise join the transport wherever it is now.
    pub fn take_over(&mut self, old: Option<(PassPlan, Arc<ParamOverrides>)>, spec: ClipFadeSpec, clock_sec: f64) {
        self.clock_sec = clock_sec;
        // The piece starts from its beginning when it starts to show, not at the
        // swap: a black dip hides the first 60% of the fade, and the fade itself
        // waits for the first decoded frames. Until then clips hold their in
        // point (so that frame decodes) and `time` stays at 0.
        for img in &mut self.images {
            if img.source().is_clip() {
                img.paused = Some(0.0);
                img.step_sec = 0.0;
            }
        }
        self.held_until = Some(spec.shows_from());
        if spec.seconds <= 0.0 {
            self.release_start();
            return;
        }
        let mut layer_ids: Vec<String> = Vec::new();
        for pass in self.layer_passes.iter().filter(|p| p.stage.is_none()) {
            if !layer_ids.contains(&pass.layer_id) {
                layer_ids.push(pass.layer_id.clone());
            }
        }
        for id in layer_ids {
            let slot = self.fades.len();
            let incoming = self.images.iter().position(|i| i.layer_id == id);
            self.fades.push(Some(LayerFade {
                layer_id: id.clone(),
                outgoing: None,
                incoming,
                seconds: spec.seconds,
                mode: spec.mode,
                started: None,
                mix: 0.0,
                drawn: true,
                enters: true,
            }));
            for pass in self.layer_passes.iter_mut().filter(|p| p.layer_id == id) {
                pass.fade = Some(PassFade { slot, from: None });
            }
        }
        let Some((mut old, overrides)) = old else { return };
        // No nesting: what `old` was still retiring carries on beside it, on its own
        // clock. A piece caught still fading in leaves from the level it reached.
        self.retiring.append(&mut old.retiring);
        let reached = old.fades.iter().flatten().filter(|f| f.enters).map(|f| f.mix.clamp(0.0, 1.0)).fold(1.0, f32::min);
        self.retiring.push(RetiringLayers {
            plan: Box::new(old),
            overrides: Some(overrides),
            seconds: spec.seconds,
            mode: spec.mode,
            started: None,
            mix: 1.0 - reached,
            head_start: 1.0 - reached,
        });
    }

    /// A piece held by [`Self::take_over`] starts now: its clips run from their in
    /// point and `time` counts from 0.
    fn release_start(&mut self) {
        let clock = self.clock_sec;
        for img in &mut self.images {
            if img.source().is_clip() {
                img.offset_sec = -clock * img.rate as f64;
                img.paused = None;
            }
        }
        self.time_origin_sec = clock;
        self.held_until = None;
    }

    /// Visit the feeds a drawing pass of this plan reads this frame (as of the last
    /// tick): the reader's own image, or the one its fade is leaving.
    pub fn drawn_feeds(&self, visit: &mut impl FnMut(&str)) {
        for (img, &drawn) in self.images.iter().zip(&self.drawn) {
            if let Some(name) = img.feed.as_deref().filter(|_| drawn) {
                visit(name);
            }
        }
        for fade in self.fades.iter().flatten().filter(|f| f.drawn) {
            if let Some(name) = fade.outgoing.as_ref().and_then(|o| o.feed.as_deref()) {
                visit(name);
            }
        }
        for r in &self.retiring {
            r.plan.drawn_feeds(visit);
        }
    }

    /// The first clip's stream and raw playhead, for tests of what a feed's clips do.
    #[cfg(test)]
    pub(crate) fn first_clip(&self) -> (Arc<Mutex<ImageSource>>, f64) {
        let img = self.images.iter().find(|i| i.source().is_clip()).expect("a clip");
        (Arc::clone(&img.source), img.playhead(self.clock_sec))
    }

    #[cfg(test)]
    pub(crate) fn clip_clock(&self) -> f64 {
        self.clock_sec
    }

    /// What the `time` uniform reads now, and whether the piece is still held at its start.
    #[cfg(test)]
    pub(crate) fn piece_time(&self) -> (f64, bool) {
        (self.clock_sec - self.time_origin_sec, self.held_until.is_some())
    }

    /// Some layer of this plan reads a feed, whether it draws or not.
    pub fn reads_a_feed(&self) -> bool {
        self.images.iter().any(|i| i.feed.is_some())
    }

    /// Still fading in or out: what a feed cleared with a fade waits for.
    pub fn is_fading(&self) -> bool {
        !self.retiring.is_empty() || !self.fades.is_empty()
    }

    /// Move every clip fade on (after this tick's clip readiness is known) and
    /// retire the finished ones: the last frame of a fade is plain `incoming`.
    fn advance_clip_fades(&mut self, gpu: &GpuContext) {
        let now = Instant::now();
        for slot in 0..self.fades.len() {
            let Some(fade) = self.fades[slot].as_mut() else { continue };
            fade.drawn = self
                .layer_passes
                .iter()
                .any(|p| p.layer_id == fade.layer_id && p.active && p.opacity > 0.0);
            let incoming_shows = fade.incoming.is_none_or(|i| self.images[i].current);
            // P2: a new layer fades in once its first bake has landed, not while it waits.
            let baked = !self.bakes.iter().any(|b| b.layer_id == fade.layer_id && b.shown.is_none());
            if fade.started.is_none() && baked && (incoming_shows || !fade.drawn) {
                fade.started = Some(now);
            }
            fade.mix = fade.started.map_or(0.0, |s| (now - s).as_secs_f32() / fade.seconds);
            self.draws_clips |= fade.drawn && fade.outgoing.as_ref().is_some_and(|o| o.source().is_clip());
            if fade.mix < 1.0 {
                continue;
            }
            self.fades[slot] = None;
            for k in 0..self.layer_passes.len() {
                if self.layer_passes[k].fade.is_some_and(|f| f.slot == slot) {
                    self.layer_passes[k].fade = None;
                    self.rebind(gpu, k);
                }
            }
        }
        if let Some(from) = self.held_until {
            let mut entering = self.fades.iter().flatten().filter(|f| f.enters).peekable();
            let shows = entering.peek().is_none() || entering.any(|f| f.started.is_some() && f.mix >= from);
            if shows {
                self.release_start();
            }
        }
        if self.fades.iter().all(Option::is_none) {
            self.fades.clear();
        }
        let clips_ready = self.clips_ready;
        self.retiring.retain_mut(|r| {
            if r.started.is_none() && clips_ready {
                r.started = Some(now);
            }
            r.mix = r.head_start + r.started.map_or(0.0, |s| (now - s).as_secs_f32() / r.seconds);
            r.mix < 1.0
        });
    }

    /// Perf-monitor PM1 GPU-MB inventory of this plan's image inputs.
    pub fn image_gpu_bytes(&self) -> u64 {
        let outgoing = self.fades.iter().flatten().filter_map(|f| f.outgoing.as_ref());
        let retiring: u64 = self.retiring.iter().map(|r| r.plan.image_gpu_bytes()).sum();
        retiring + self.images.iter().chain(outgoing).map(LayerImage::gpu_bytes).sum::<u64>()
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
    pub fn tick(&mut self, gpu: &GpuContext, ctx: &FrameContext, overrides: &ParamOverrides, upload: bool) {
        self.tick_bakes(gpu);
        let prev_clock = std::mem::replace(&mut self.clock_sec, ctx.elapsed_sec as f64);
        // K8: what the transport advanced (speed master applied, 0 when paused),
        // capped so a hitch can't blow up a simulation.
        self.dt = (self.clock_sec - prev_clock).clamp(0.0, MAX_MEMORY_DT) as f32;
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
            .any(|p| layer_flag(overrides, &p.layer_id, LAYER_SOLO));
        for pass in &mut self.layer_passes {
            // A stage feeds its layer, whose own fader is the one the operator has.
            pass.opacity = if pass.stage.is_some() { 1.0 } else { layer_opacity(overrides, &pass.layer_id, any_solo) };
            pass.wall = if pass.stage.is_some() { 0.0 } else { layer_wall(overrides, &pass.layer_id) };
            // P2: no bake to read yet, nothing to draw (nor decode, nor update).
            if pass.bake.is_some_and(|b| self.bakes[b].shown.is_none()) {
                pass.opacity = 0.0;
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
        for pass in self.layer_passes.iter_mut().rev() {
            let Some(output) = pass.stage else { continue };
            pass.active = self.drawn[output] && pass.opacity > 0.0;
            if let Some((i, _, _)) = pass.image {
                self.drawn[i] |= pass.active;
            }
        }

        // Which clips show their playhead frame. A stream that sat idle
        // (muted, picked out, design leg unrendered) holds an old frame; it
        // stays unbound (transparent) for the frame or two the decoder
        // needs, instead of flashing stale content.
        let mut ready = true;
        let mut draws_clips = false;
        for (img, &drawn) in self.images.iter_mut().zip(&self.drawn) {
            img.step_sec = if img.paused.is_some() { 0.0 } else { (self.clock_sec - prev_clock) * img.rate as f64 };
            let playhead = img.playhead(self.clock_sec);
            let source = img.source.lock().unwrap_or_else(|e| e.into_inner());
            let on_playhead = source.is_current(playhead, img.step_sec, img.window);
            // A seek keeps the old frame up until the decoder lands (no blink).
            img.current = on_playhead || (img.seeking && source.has_frame());
            img.seeking &= !on_playhead;
            // A reader counts: the feed renders only when it does, and the feed's
            // decoders need a per-frame playhead just the same.
            draws_clips |= drawn && (source.is_clip() || img.feed.is_some());
            drop(source);
            ready &= !drawn || img.current;
        }
        self.clips_ready = ready;
        self.draws_clips = draws_clips;
        self.uniforms_fresh = upload;
        if !self.fades.is_empty() || !self.retiring.is_empty() {
            self.advance_clip_fades(gpu);
        }
        if self.held_until.is_some() {
            if self.fades.is_empty() {
                self.release_start();
            } else {
                self.time_origin_sec = self.clock_sec;
            }
        }
        for r in &mut self.retiring {
            r.plan.leaving = Some((r.mix, r.mode));
            r.plan.tick(gpu, ctx, r.overrides.as_deref().unwrap_or(overrides), upload);
            self.draws_clips |= r.plan.draws_clips();
        }

        for f in &self.clip_follows {
            let value = f.source.as_ref().map_or(0.0, |(i, envelope)| {
                envelope.at(f.follow.feature, self.images[*i].playhead(self.clock_sec))
            });
            f.follow.set(value);
        }

        self.tick_memories(gpu, upload);
        self.tick_slots(upload);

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
            time: (self.clock_sec - self.time_origin_sec) as f32,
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
        let stride = self.uniform_stride;
        write_slot(&mut self.uniform_bytes, 0, stride, bytemuck::bytes_of(&frame));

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
            params.wall = pass.wall;
            for &(i, k) in &pass.integrated {
                params.params_i[i / 4][i % 4] = self.integrators[k].shader_value();
            }
            // A clip binds only once its first frame has landed (the zeroed
            // texture would read as a colour cast under HAP Q's YCoCg).
            if let Some((i, b, enc)) = pass.image {
                if self.images[i].current {
                    params = params.with_image(b, enc);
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
                        params.with_fade(f.from, fade.mix, fade.mode)
                    };
                }
            }
            if let Some((mix, mode)) = self.leaving.filter(|_| pass.stage.is_none()) {
                params = params.with_layer_fade(mix, mode, true);
            }
            write_slot(&mut self.uniform_bytes, pass.slot, stride, bytemuck::bytes_of(&params));
        }
        // One staging allocation per leg per rendered frame.
        gpu.queue.write_buffer(&self.uniforms, 0, &self.uniform_bytes);
    }

    /// shader-memory K8/K10, once per tick after the draw flags: which memories draw
    /// and update this frame. A memory is made on its layer's first drawn frame; an
    /// update runs only when the layer draws, the leg renders and `dt` > 0 (a paused
    /// memory stays exactly as it is). Running flips the front texture, so the passes'
    /// two bind groups swap: the update reads last frame's, `effect()` this frame's.
    fn tick_memories(&mut self, gpu: &GpuContext, upload: bool) {
        for m in 0..self.memories.len() {
            let stages_only = self.stages_only;
            let drawn = self.layer_passes.iter().any(|p| {
                p.memory == Some(m) && p.active && p.opacity > 0.0 && (p.stage.is_some() || !stages_only)
            });
            let lm = &mut self.memories[m];
            lm.drawn = drawn;
            lm.run = false;
            if !drawn || !upload {
                continue;
            }
            if lm.memory.is_none() {
                let size = memory::memory_size(lm.rect, lm.shape.divisor());
                lm.memory = Some(Arc::new(Mutex::new(Memory::new(gpu, size, &lm.layer_id))));
                lm.bound_front = 0;
                self.rebind_memory(gpu, m);
            }
            let lm = &mut self.memories[m];
            let shared = lm.memory.clone().expect("made above");
            let mut mem = memory::lock(&shared);
            if mem.pending_clear {
                mem.age = 0;
            }
            // K13: `steps` updates back to back, each flipping the pair.
            let steps = lm.shape.steps.max(1);
            if self.dt > 0.0 {
                mem.front ^= (steps & 1) as usize;
                lm.run = true;
            }
            lm.age = mem.age;
            if lm.run {
                lm.age = mem.age.saturating_add(steps - 1);
                mem.age = mem.age.saturating_add(steps);
            }
            let front = mem.front;
            drop(mem);
            if lm.bound_front != front {
                lm.bound_front = front;
                for pass in self.layer_passes.iter_mut().filter(|p| p.memory == Some(m)) {
                    if let Some(read) = pass.memory_read.as_mut() {
                        std::mem::swap(&mut pass.bind_group, read);
                    }
                    if let Some((main, Some(read))) = pass.slots_alt.as_mut() {
                        std::mem::swap(main, read);
                    }
                }
            }
        }
    }

    /// shader-memory K12 (K8/K10 as for memory), once per tick after the draw flags:
    /// which slots tick this frame, and through which pass. A tick runs only when the
    /// layer draws, the leg renders and `dt` > 0 (paused slots hold), once per layer
    /// per frame (not per step), with the LayerParams of its first drawing region.
    fn tick_slots(&mut self, upload: bool) {
        let stages_only = self.stages_only;
        for k in 0..self.slot_sets.len() {
            let tick_pass = (0..self.layer_passes.len())
                .filter(|&i| {
                    let p = &self.layer_passes[i];
                    p.slots == Some(k) && p.active && p.opacity > 0.0 && (p.stage.is_some() || !stages_only)
                })
                .min_by_key(|&i| self.layer_passes[i].identity.region_index);
            let ls = &mut self.slot_sets[k];
            ls.drawn = tick_pass.is_some() && upload;
            ls.run = ls.drawn && self.dt > 0.0;
            ls.tick_pass = tick_pass;
            let mut st = ls.slots.state();
            if st.pending_clear {
                st.age = 0;
            }
            if ls.run {
                ls.age = st.age;
                st.age = st.age.saturating_add(1);
                // The tick renders into the other texture, which becomes the front.
                st.front ^= 1;
            } else {
                ls.age = st.age.saturating_sub(1);
            }
            let front = st.front;
            drop(st);
            // The passes' bind groups follow the front; the alternates (the old front)
            // are what the tick reads through.
            if ls.bound_front != front {
                ls.bound_front = front;
                for pass in self.layer_passes.iter_mut().filter(|p| p.slots == Some(k)) {
                    if let Some((main, read)) = pass.slots_alt.as_mut() {
                        std::mem::swap(&mut pass.bind_group, main);
                        if let (Some(a), Some(b)) = (pass.memory_read.as_mut(), read.as_mut()) {
                            std::mem::swap(a, b);
                        }
                    }
                }
            }
        }
    }

    /// One layer's tick (K12) into `encoder`, rendering the slots' front texture
    /// through its tick pass's alternate bind group (the old front: last frame's
    /// values), or, when the pass's memory flipped this frame, the alternate reading
    /// last frame's memory too (so `sample_feedback` inside `tick` is last frame's,
    /// like `slot`).
    fn encode_tick(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        k: usize,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let ls = &self.slot_sets[k];
        let Some(lp) = ls.tick_pass.map(|i| &self.layer_passes[i]) else { return };
        // The effect lost its `tick` in an edit the registry hasn't caught up with.
        let Some(tick) = gpu.pipeline_cache.get(&lp.pipeline_key).and_then(|p| p.tick.as_ref()) else { return };
        let Some((main, read)) = lp.slots_alt.as_ref() else { return };
        let flipped = lp.memory.is_some_and(|m| self.memories[m].run && self.memories[m].shape.steps & 1 == 1);
        let bind_group = if flipped { read.as_ref().unwrap_or(main) } else { main };
        ls.slots.encode_tick(encoder, ls.bound_front, tick, bind_group, timestamp_writes);
    }

    /// `layer.clearMemory` (M1c): the layer's memory, and its stages', go to 0 the
    /// next frame it draws, and `feedback_age()` reads 0; its slots too (K12,
    /// `slots_age()` 0). False when the layer keeps neither memory nor slots on this
    /// plan.
    pub fn clear_memory(&mut self, layer: &str) -> bool {
        let stages: Vec<&str> = self
            .scene
            .layers
            .iter()
            .filter(|l| l.id == layer)
            .flat_map(|l| l.stages.iter().map(|s| s.id.as_str()))
            .collect();
        let mut found = false;
        for lm in self.memories.iter().filter(|m| m.layer_id == layer || stages.contains(&m.layer_id.as_str())) {
            found = true;
            if let Some(mem) = &lm.memory {
                let mut mem = memory::lock(mem);
                mem.pending_clear = true;
                mem.age = 0;
            }
        }
        for ls in self.slot_sets.iter().filter(|s| s.layer_id == layer || stages.contains(&s.layer_id.as_str())) {
            found = true;
            let mut st = ls.slots.state();
            st.pending_clear = true;
            st.age = 0;
        }
        found
    }

    /// A TAKE starts (shader-memory K10): this design plan is about to become live.
    /// Each memory starts from what live holds for the same layer, effect and box, and
    /// from 0 otherwise, so the wall never shows the draft's memory: a TAKE of a dial
    /// tweak continues the trails on the wall, a new layer grows from empty there.
    /// Done when the ramp starts rather than when it ends, so the crossfade itself
    /// already shows it and nothing pops when it completes.
    pub fn seed_memory_from(&mut self, gpu: &GpuContext, live: &PassPlan) {
        let mut encoder = None;
        for m in 0..self.memories.len() {
            let source = live
                .memories
                .iter()
                .find(|l| l.same_memory(&self.memories[m]))
                .and_then(|l| l.memory.clone());
            let Some(source) = source else {
                if let Some(mem) = &self.memories[m].memory {
                    let mut mem = memory::lock(mem);
                    mem.pending_clear = true;
                    mem.age = 0;
                }
                continue;
            };
            if self.memories[m].memory.is_none() {
                let lm = &mut self.memories[m];
                let size = memory::memory_size(lm.rect, lm.shape.divisor());
                lm.memory = Some(Arc::new(Mutex::new(Memory::new(gpu, size, &lm.layer_id))));
                lm.bound_front = 0;
                self.rebind_memory(gpu, m);
            }
            let target = self.memories[m].memory.clone().expect("made above");
            let (src, mut dst) = (memory::lock(&source), memory::lock(&target));
            let encoder = encoder.get_or_insert_with(|| {
                gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("memory seed (TAKE)") })
            });
            let (w, h) = dst.size();
            encoder.copy_texture_to_texture(
                src.texture(src.front).as_image_copy(),
                dst.texture(dst.front).as_image_copy(),
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            dst.age = src.age;
            dst.pending_clear = src.pending_clear;
        }
        // K12: slots copy K10's rule unchanged.
        for ls in &self.slot_sets {
            let source = live.slot_sets.iter().find(|l| l.same_slots(&ls.layer_id, &ls.effect));
            let Some(source) = source else {
                let mut st = ls.slots.state();
                st.pending_clear = true;
                st.age = 0;
                continue;
            };
            if Arc::ptr_eq(&source.slots, &ls.slots) {
                continue;
            }
            let encoder = encoder.get_or_insert_with(|| {
                gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("memory seed (TAKE)") })
            });
            ls.slots.encode_copy_from(encoder, &source.slots);
        }
        if let Some(encoder) = encoder {
            gpu.queue.submit([encoder.finish()]);
        }
    }

    /// The layers (and stages) of this plan that keep a memory, in plan order.
    pub fn memory_layers(&self) -> impl Iterator<Item = &str> {
        self.memories.iter().map(|m| m.layer_id.as_str())
    }

    /// The layers (and stages) of this plan that keep slots (K12), in plan order.
    pub fn slot_layers(&self) -> impl Iterator<Item = &str> {
        self.slot_sets.iter().map(|s| s.layer_id.as_str())
    }

    /// One layer's 64 slot values, read back (blocking: tests and offscreen tools).
    pub fn slot_values(&self, gpu: &GpuContext, layer: &str) -> Option<Vec<[f32; 4]>> {
        Some(self.slot_sets.iter().find(|s| s.layer_id == layer)?.slots.read_back(gpu))
    }

    /// Perf-monitor's GPU-MB inventory: this plan's memory (and slot) textures.
    pub fn memory_gpu_bytes(&self) -> u64 {
        let own: u64 = self.memories.iter().filter_map(|m| m.memory.as_ref()).map(|m| memory::lock(m).gpu_bytes()).sum::<u64>()
            + self.slot_sets.iter().map(|s| s.slots.gpu_bytes()).sum::<u64>();
        own + self.retiring.iter().map(|r| r.plan.memory_gpu_bytes()).sum::<u64>()
    }

    /// Each drawn memory's front picture, read back (blocking: offscreen tools only):
    /// `(layer id, layer box in uv, per-channel mean, per-channel max of |v|)`.
    pub fn read_memories(&self, gpu: &GpuContext) -> Vec<(String, [f32; 4], [f32; 4], [f32; 4])> {
        let mut out = Vec::new();
        for lm in &self.memories {
            let texels = lm.memory.as_ref().map(|m| read_memory(gpu, &memory::lock(m)).2).unwrap_or_default();
            let (mut sum, mut max) = ([0f64; 4], [0f32; 4]);
            for t in &texels {
                for c in 0..4 {
                    sum[c] += t[c] as f64;
                    max[c] = max[c].max(t[c].abs());
                }
            }
            let n = (texels.len() as f64).max(1.0);
            let mean = sum.map(|v| (v / n) as f32);
            out.push((lm.layer_id.clone(), lm.box_uv, mean, max));
        }
        out
    }

    /// One layer's memory texels, row-major in memory pixels (tests).
    #[cfg(test)]
    fn memory_texels(&self, gpu: &GpuContext, layer: &str) -> Option<(u32, u32, Vec<[f32; 4]>)> {
        let lm = self.memories.iter().find(|m| m.layer_id == layer)?;
        Some(read_memory(gpu, &memory::lock(lm.memory.as_ref()?)))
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

    /// C5 clip uploads for a frame this plan renders: each clip a drawing
    /// pass samples asks its decoder for the playhead frame and encodes at
    /// most one staging→texture copy. Encode before [`Self::encode_composite`]
    /// into the same encoder; call [`Self::after_submit`] after the submit.
    /// Reads the per-image draw flags this frame's [`Self::tick`] computed.
    ///
    /// A clip this upload makes current (unmute, TAKE, a stream waking from
    /// idle) binds **this** frame: [`Self::tick`] judged it before the
    /// upload and wrote its passes unbound, so their slots get the bind
    /// flag patched in — one `write_buffer` over the patched slot range,
    /// only on such a transition frame. `write_buffer` lands before the
    /// submit's commands, so the composite reads the patched slot. Still
    /// "a clip binds only while current" (§2.4): the texture now holds
    /// the playhead frame.
    pub fn encode_uploads(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut newly_current = false;
        for (img, &drawn) in self.images.iter_mut().zip(&self.drawn) {
            // Muted / picked-out clips don't decode: no want, no upload.
            if drawn {
                let playhead = img.playhead(self.clock_sec);
                let now_current = {
                    let mut source = img.source();
                    source.encode_upload(encoder, playhead, img.window);
                    !img.current && source.is_current(playhead, img.step_sec, img.window)
                };
                if now_current {
                    img.current = true;
                    newly_current = true;
                }
            }
        }
        for r in &mut self.retiring {
            r.plan.encode_uploads(gpu, encoder);
        }
        // A fade's outgoing clip plays on. No bind flag to watch: it had a
        // frame when it started, and a late one beats a blank.
        for fade in self.fades.iter().flatten().filter(|f| f.drawn) {
            if let Some(out) = &fade.outgoing {
                out.source().encode_upload(encoder, out.playhead(self.clock_sec), out.window);
            }
        }
        if newly_current {
            self.clips_ready = self.images.iter().zip(&self.drawn).all(|(img, &d)| !d || img.current);
            if self.uniforms_fresh {
                self.bind_newly_current(gpu);
            }
        }
    }

    /// Set the bind flag on every drawing pass whose image is current but
    /// whose slot (written by this frame's tick) still says unbound, and
    /// upload the patched slot range.
    fn bind_newly_current(&mut self, gpu: &GpuContext) {
        let stride = self.uniform_stride;
        let size = std::mem::size_of::<LayerParamsGpu>();
        let mut range: Option<(usize, usize)> = None;
        for pass in &self.layer_passes {
            let Some((i, b, enc)) = pass.image else { continue };
            if !pass.active || pass.opacity <= 0.0 || !self.images[i].current {
                continue;
            }
            let at = pass.slot * stride;
            let bytes = &mut self.uniform_bytes[at..at + size];
            let params: LayerParamsGpu = bytemuck::pod_read_unaligned(bytes);
            if params.image_meta[0] != 0.0 {
                continue; // bound at tick already
            }
            bytes.copy_from_slice(bytemuck::bytes_of(&params.with_image(b, enc)));
            range = Some(range.map_or((at, at + size), |(lo, hi)| (lo.min(at), hi.max(at + size))));
        }
        if let Some((lo, hi)) = range {
            gpu.queue
                .write_buffer(&self.uniforms, lo as u64, &self.uniform_bytes[lo..hi]);
        }
    }

    /// Every clip a drawing pass samples shows its playhead frame (as of the
    /// last tick). The promote gate: a TAKE starts once this holds.
    pub fn clips_ready(&self) -> bool {
        self.clips_ready
    }

    /// Every `clip.energy` param has its clip's curve; until then it reads 0.
    pub fn clip_energy_ready(&self) -> bool {
        self.clip_follows.iter().all(|f| f.source.as_ref().is_none_or(|(_, e)| e.is_ready()))
    }

    /// Clip streams this plan opened (stills and stage outputs aren't).
    pub fn clip_count(&self) -> usize {
        self.images.iter().filter(|i| i.source().is_clip()).count()
    }

    /// A drawing pass samples a video clip (as of the last tick). Such a
    /// leg can't render sparsely: its decoders prefetch along the per-render
    /// playhead stride, and a ~4-frame stride quantizes into missed
    /// (stale) frames — so `Core` renders it every frame while demanded.
    pub fn draws_clips(&self) -> bool {
        self.draws_clips
    }

    /// Return consumed clip staging slots to their decoders (re-map). Must
    /// follow the submit that carried [`Self::encode_uploads`]' copies.
    /// Returns whether the plan plays any clip — the caller then drives one
    /// `PollType::Poll` per frame (not one per leg) so the re-map callbacks
    /// fire.
    pub fn after_submit(&mut self) -> bool {
        let mut clips = false;
        for img in &self.images {
            let mut source = img.source();
            source.after_submit();
            clips |= source.is_clip();
        }
        for out in self.fades.iter().flatten().filter_map(|f| f.outgoing.as_ref()) {
            let mut source = out.source();
            source.after_submit();
            clips |= source.is_clip();
        }
        for r in &mut self.retiring {
            clips |= r.plan.after_submit();
        }
        clips
    }

    /// Render this plan's chain stages, upstream first, into their outputs, then the
    /// memory updates: after [`Self::encode_uploads`] (a stage or an update may play
    /// a clip), before the composite that reads them. A stage with `update` runs it
    /// just before its own pass (it may read the stage upstream); the layers' updates
    /// follow every stage (shader-memory K1, K4). Costs two branches without any.
    pub fn encode_stages(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        timer: &mut Option<crate::gpu_timing::GpuTimer>,
    ) {
        for r in &self.retiring {
            r.plan.encode_stages(gpu, encoder, &mut None);
        }
        // An operator's Clear or a TAKE's fresh start lands on the frame the layer draws.
        for lm in self.memories.iter().filter(|m| m.drawn) {
            if let Some(mem) = &lm.memory {
                let mut mem = memory::lock(mem);
                if mem.pending_clear {
                    mem.encode_clear(encoder);
                }
            }
        }
        for ls in self.slot_sets.iter().filter(|s| s.drawn) {
            if ls.slots.state().pending_clear {
                ls.slots.encode_clear(encoder);
            }
        }
        // K12: a tick runs before its layer's updates; a stage's just before its own.
        let ticks_here = |i: usize| self.slot_sets.iter().position(|s| s.run && s.tick_pass == Some(i));
        let running: Vec<(usize, &LayerPass)> = self
            .layer_passes
            .iter()
            .enumerate()
            .take_while(|(_, p)| p.stage.is_some())
            .filter(|(_, p)| p.active)
            .collect();
        if !running.is_empty() {
            // One timed span over every stage pass (and their ticks and updates): begin
            // on the first render pass, end on the last.
            let updates: usize = running
                .iter()
                .filter_map(|(_, p)| p.memory.filter(|&m| self.memories[m].run))
                .map(|m| self.memories[m].shape.steps.max(1) as usize)
                .sum();
            let ticks = running.iter().filter(|(i, _)| ticks_here(*i).is_some()).count();
            let count = running.len() + updates + ticks;
            let writes = timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Stages));
            let span = |k: usize| span_writes(writes.as_ref(), k, count);
            let mut k = 0;
            for (i, lp) in running {
                if let Some(s) = ticks_here(i) {
                    self.encode_tick(gpu, encoder, s, span(k));
                    k += 1;
                }
                if let Some(m) = lp.memory.filter(|&m| self.memories[m].run) {
                    k += self.encode_update(gpu, encoder, m, writes.as_ref(), k, count);
                }
                let output = self.images[lp.stage.expect("filtered above")].source();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("chain stage pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: output.view(),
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
                    timestamp_writes: span(k),
                });
                k += 1;
                // No pipeline (its effect went): transparent until the next rebuild.
                let Some(pipeline) = gpu.pipeline_cache.get(&lp.pipeline_key) else { continue };
                let [x, y, w, h] = lp.scissor.unwrap_or([0, 0, gpu.composite_width, gpu.composite_height]);
                if w == 0 || h == 0 {
                    continue;
                }
                pass.set_pipeline(pipeline);
                pass.set_scissor_rect(x, y, w, h);
                pass.set_bind_group(0, &lp.bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        // The layers' own ticks (K12), before any update: one render pass each (+ a
        // 1 KB copy). GPU pass `slots`.
        let layer_ticks: Vec<usize> = (0..self.slot_sets.len())
            .filter(|&s| {
                let ls = &self.slot_sets[s];
                ls.run && ls.tick_pass.is_some_and(|i| self.layer_passes[i].stage.is_none())
            })
            .collect();
        if !layer_ticks.is_empty() {
            let writes = timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Slots));
            let count = layer_ticks.len();
            for (k, s) in layer_ticks.into_iter().enumerate() {
                self.encode_tick(gpu, encoder, s, span_writes(writes.as_ref(), k, count));
            }
        }
        // The layers' own updates: one render pass per memory, one scissored draw
        // per drawing region (K4). GPU pass `memory`.
        let layer_updates: Vec<usize> = (0..self.memories.len())
            .filter(|&m| {
                self.memories[m].run && self.layer_passes.iter().any(|p| p.memory == Some(m) && p.stage.is_none())
            })
            .collect();
        if layer_updates.is_empty() {
            return;
        }
        // One timed span over every step of every memory.
        let count: usize = layer_updates.iter().map(|&m| self.memories[m].shape.steps.max(1) as usize).sum();
        let writes = timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Memory));
        let mut k = 0;
        for m in layer_updates {
            k += self.encode_update(gpu, encoder, m, writes.as_ref(), k, count);
        }
    }

    /// One memory's update (K1, K4, K13): its `steps` render passes back to back, so
    /// step n + 1 reads step n's picture; the last renders into the front texture
    /// (flipped by this frame's tick), each step into the texture the next one reads.
    /// One draw per drawing pass per step, scissored to that region's box, through the
    /// bind group reading the other texture: `memory_read` for a step with an even
    /// number of steps after it, else the main `bind_group` (it reads the front). Each
    /// draw's instance is that number (`_memory_back`, for `feedback_age`). Textures
    /// load first, so what no region drew keeps its picture. `writes` + `k`/`count`
    /// place the passes in a timed span; returns how many passes it encoded.
    fn encode_update(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        m: usize,
        writes: Option<&wgpu::RenderPassTimestampWrites<'_>>,
        k: usize,
        count: usize,
    ) -> usize {
        let lm = &self.memories[m];
        let Some(shared) = &lm.memory else { return 0 };
        let mem = memory::lock(shared);
        let steps = lm.shape.steps.max(1);
        let stages_only = self.stages_only;
        for step in 0..steps {
            let back = steps - 1 - step;
            let target = if back % 2 == 0 { mem.front } else { 1 - mem.front };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("memory update"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: mem.view(target),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: span_writes(writes, k + step as usize, count),
            });
            for lp in self.layer_passes.iter().filter(|p| {
                p.memory == Some(m) && p.active && p.opacity > 0.0 && (p.stage.is_some() || !stages_only)
            }) {
                // The effect lost its `update` in an edit the registry hasn't caught up with.
                let Some(update) = gpu.pipeline_cache.get(&lp.pipeline_key).and_then(|p| p.update.as_ref()) else { continue };
                let Some(read) = lp.memory_read.as_ref() else { continue };
                let read = if back % 2 == 0 { read } else { &lp.bind_group };
                let [x, y, w, h] = lp.update_scissor;
                if w == 0 || h == 0 {
                    continue;
                }
                pass.set_pipeline(update);
                pass.set_scissor_rect(x, y, w, h);
                pass.set_bind_group(0, read, &[]);
                pass.draw(0..3, back..back + 1);
            }
        }
        steps as usize
    }

    /// Encode the per-layer composite pass into `encoder`, targeting
    /// `target_view` — the plan's own leg composite (§5.6: live and design
    /// each own a target). Shared by the presented path and the
    /// occluded/offscreen path; `Core` owns pass ordering.
    pub fn encode_composite(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("composite pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(self.clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes,
        });
        self.draw_passes(gpu, &mut pass, |p| p.stage.is_none());
        for r in self.retiring.iter().filter(|r| !r.plan.stages_only) {
            // `draw_passes` starts from the full-target scissor.
            pass.set_scissor_rect(0, 0, gpu.composite_width, gpu.composite_height);
            r.plan.draw_passes(gpu, &mut pass, |p| p.stage.is_none());
        }
    }

    /// Draw the passes `keep` admits into an open composite pass.
    fn draw_passes(&self, gpu: &GpuContext, pass: &mut wgpu::RenderPass<'_>, keep: impl Fn(&LayerPass) -> bool) {
        // Avoid redundant pipeline switches when consecutive passes share one.
        let mut bound: Option<&str> = None;
        // Region passes shade only their mask's box (§2.4 output bounds);
        // the render pass starts with the full-target scissor.
        let (cw, ch) = (gpu.composite_width, gpu.composite_height);
        let full = [0, 0, cw, ch];
        let mut scissor = full;
        for lp in &self.layer_passes {
            if !lp.active || lp.opacity <= 0.0 || !keep(lp) {
                // Picked out this cycle (§5.2) — the pass stays in the plan
                // so re-picking is a flag flip, but it draws nothing. A
                // faded-out/muted layer likewise costs no GPU work.
                continue;
            }
            let rect = lp.scissor.map_or(full, |[x, y, w, h]| {
                let (x, y) = (x.min(cw), y.min(ch));
                [x, y, w.min(cw - x), h.min(ch - y)]
            });
            if rect[2] == 0 || rect[3] == 0 {
                // All-zero mask: nothing to light.
                continue;
            }
            let pipeline = match gpu.pipeline_cache.get(&lp.pipeline_key) {
                Some(p) => p,
                None => {
                    // Pipeline went missing (effect removed). Skip the
                    // pass; the previous frame's output stays on screen
                    // until the next plan rebuild.
                    continue;
                }
            };
            if bound != Some(lp.pipeline_key.as_str()) {
                pass.set_pipeline(pipeline);
                bound = Some(lp.pipeline_key.as_str());
            }
            if rect != scissor {
                pass.set_scissor_rect(rect[0], rect[1], rect[2], rect[3]);
                scissor = rect;
            }
            pass.set_bind_group(0, &lp.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Render one layer's passes alone (as of the last tick) into a fresh
    /// composite-sized texture — the effect library's thumbnail. Returns the
    /// texture and the pixel rect `[x, y, w, h]` its passes cover, or `None`
    /// when the layer draws nothing right now (muted, faded, picked out,
    /// or not in this plan).
    pub fn render_layer_alone(
        &self,
        gpu: &GpuContext,
        layer: &str,
    ) -> Option<(wgpu::Texture, [u32; 4])> {
        let (cw, ch) = (gpu.composite_width, gpu.composite_height);
        let drawn: Vec<&LayerPass> = self
            .layer_passes
            .iter()
            .filter(|p| p.layer_id == layer && p.active && p.opacity > 0.0)
            .collect();
        if drawn.is_empty() {
            return None;
        }
        // Union of the passes' scissors; a full-canvas pass covers it all.
        let mut rect: Option<[u32; 4]> = None;
        for p in &drawn {
            let [x, y, w, h] = p.scissor.unwrap_or([0, 0, cw, ch]);
            let (x, y) = (x.min(cw), y.min(ch));
            let (x1, y1) = ((x + w).min(cw), (y + h).min(ch));
            rect = Some(match rect {
                None => [x, y, x1, y1],
                Some([a, b, c, d]) => [a.min(x), b.min(y), c.max(x1), d.max(y1)],
            });
        }
        let [x0, y0, x1, y1] = rect?;
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("layer thumbnail target"),
            size: wgpu::Extent3d {
                width: cw,
                height: ch,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::gpu::COMPOSITE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("layer thumbnail encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("layer thumbnail pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(self.clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: None,
            });
            self.draw_passes(gpu, &mut pass, |p| p.layer_id == layer);
        }
        gpu.queue.submit(std::iter::once(encoder.finish()));
        Some((texture, [x0, y0, x1 - x0, y1 - y0]))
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
/// Confine the layer's light to where the wall returns it (0..1, default 0;
/// shader-memory W1). Applied by `fs_main` after `effect()`, like the fader.
pub const LAYER_WALL: &str = "@wall";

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

/// The `@wall` override for one layer: default 0 (off), clamped 0..1.
pub(crate) fn layer_wall(overrides: &ParamOverrides, layer: &str) -> f32 {
    overrides.get(layer, LAYER_WALL).map(|v| v.clamp(0.0, 1.0)).unwrap_or(0.0)
}

/// Pixel scissor `[x, y, w, h]` on a `canvas_px` composite for a region whose
/// mask is non-zero only inside `support_uv` (on a `mask_px` atlas).
///
/// Provably lossless for an effect scaled by its `mask` argument: the
/// linear mask filter reaches half a texel past the support, so outside
/// `support ± 1 texel` (+1 composite pixel of rounding slack) every
/// fragment's mask is exactly 0. Zero-area support → zero-area rect.
pub(crate) fn region_scissor(support_uv: [f32; 4], mask_px: (u32, u32), canvas_px: (u32, u32)) -> [u32; 4] {
    let [u0, v0, u1, v1] = support_uv;
    if u1 <= u0 || v1 <= v0 {
        return [0, 0, 0, 0];
    }
    let axis = |lo: f32, hi: f32, texels: u32, px: u32| -> (u32, u32) {
        let pad = 1.0 / texels.max(1) as f32;
        let a = ((lo - pad) * px as f32).floor() - 1.0;
        let b = ((hi + pad) * px as f32).ceil() + 1.0;
        let a = a.clamp(0.0, px as f32) as u32;
        let b = b.clamp(0.0, px as f32) as u32;
        (a, b.saturating_sub(a))
    };
    let (x, w) = axis(u0, u1, mask_px.0, canvas_px.0);
    let (y, h) = axis(v0, v1, mask_px.1, canvas_px.1);
    [x, y, w, h]
}

/// The one surface a `merge: true` layer's passes share (each keeps its own
/// mask slice, scissor and `z`): the identity every pass reads, and the box a
/// `placement: "region"` clip lands in. So one shader or clip spans the members
/// instead of restarting in each.
/// The deck row a `canvas` layer sits on (the app's `CANVAS_TARGET`).
const CANVAS_TARGET: &str = "_canvas";

/// A `canvas` layer's one surface: the whole frame, centred, as its own box.
fn canvas_surface() -> (RegionIdentity, [f32; 4]) {
    let identity = RegionIdentity {
        region_seed: seed01(CANVAS_TARGET),
        region_index: 0,
        region_count: 1,
        centroid_uv: [0.5, 0.5],
        bbox_uv: [0.0, 0.0, 1.0, 1.0],
    };
    (identity, [0.0, 0.0, 1.0, 1.0])
}

fn merged_surface(pack: &LoadedPack, slices: &[u32]) -> (RegionIdentity, [f32; 4]) {
    let mut ids: Vec<&str> = slices
        .iter()
        .map(|&s| pack.manifest.regions[s as usize].id.as_str())
        .collect();
    ids.sort_unstable();

    let mut bbox_uv = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    let (mut weight, mut cx, mut cy) = (0.0f64, 0.0f64, 0.0f64);
    for &s in slices {
        let geom = &pack.geoms[s as usize];
        let [x0, y0, x1, y1] = geom.bbox_uv;
        bbox_uv = [bbox_uv[0].min(x0), bbox_uv[1].min(y0), bbox_uv[2].max(x1), bbox_uv[3].max(y1)];
        let w = pack.mask_weights[s as usize];
        weight += w;
        cx += geom.centroid_uv[0] as f64 * w;
        cy += geom.centroid_uv[1] as f64 * w;
    }
    let centroid_uv = if weight > 0.0 {
        [(cx / weight) as f32, (cy / weight) as f32]
    } else {
        // All-zero masks: nothing draws, any point in the union will do.
        [(bbox_uv[0] + bbox_uv[2]) * 0.5, (bbox_uv[1] + bbox_uv[3]) * 0.5]
    };
    let identity = RegionIdentity {
        region_seed: seed01(&ids.join(",")),
        region_index: 0,
        region_count: 1,
        centroid_uv,
        bbox_uv,
    };
    (identity, pack.group_box_uv(slices))
}

/// C5 placement rect (uv) for one pass. The target box is the whole canvas,
/// or `region_box`: the region's own padded `source_box` (C4; `bbox` when the
/// pack has none), or a merged surface's shared box, so one clip fits whichever
/// region it is bound to. The image is
/// then fit into the box uniformly and centred — "contain", never stretched
/// (the D8 rule: a clip rendered at a model's native aspect is close to, not
/// exactly, its box; contain is the exact inverse of the model's
/// cover-crop). Outside the fitted rect `sample_image` is transparent.
///
/// That is the default. A deck clip that wasn't rendered for this surface
/// names its own: `bounds` = the target's tight rectangle (`bbox`, a merged
/// group's union), `fit` = how it resizes into the box, then zoom, pan and
/// flips on the result. A flip inverts the rect, which `with_image` honours.
fn image_box(
    place: ImagePlace,
    region_box: [f32; 4],
    bbox: [f32; 4],
    image_px: (u32, u32),
    canvas_px: (u32, u32),
) -> [f32; 4] {
    let target = match place.placement {
        ImagePlacement::Canvas => [0.0, 0.0, 1.0, 1.0],
        ImagePlacement::Region => region_box,
        ImagePlacement::Bounds => bbox,
    };
    let [x0, y0, x1, y1] = fit_uv(place.fit, target, image_px, canvas_px);
    let (hw, hh) = ((x1 - x0) * 0.5 * place.zoom, (y1 - y0) * 0.5 * place.zoom);
    let cx = (x0 + x1) * 0.5 + place.pan[0] * (target[2] - target[0]);
    let cy = (y0 + y1) * 0.5 + place.pan[1] * (target[3] - target[1]);
    let (l, r) = if place.flip_h { (cx + hw, cx - hw) } else { (cx - hw, cx + hw) };
    let (t, b) = if place.flip_v { (cy + hh, cy - hh) } else { (cy - hh, cy + hh) };
    [l, t, r, b]
}

/// Resize an `image_px`-sized image into `target` (uv on a `canvas_px`
/// canvas), centred. Aspects compare in pixels, not uv.
fn fit_uv(fit: ImageFit, target: [f32; 4], image_px: (u32, u32), canvas_px: (u32, u32)) -> [f32; 4] {
    let [x0, y0, x1, y1] = target;
    let box_w = (x1 - x0) * canvas_px.0 as f32;
    let box_h = (y1 - y0) * canvas_px.1 as f32;
    let (iw, ih) = (image_px.0.max(1) as f32, image_px.1.max(1) as f32);
    if box_w <= 0.0 || box_h <= 0.0 {
        return target;
    }
    let scale = match fit {
        ImageFit::Stretch => return target,
        ImageFit::Contain => (box_w / iw).min(box_h / ih),
        ImageFit::Fill => (box_w / iw).max(box_h / ih),
        ImageFit::Original => 1.0,
    };
    let (fw, fh) = (iw * scale / canvas_px.0 as f32, ih * scale / canvas_px.1 as f32);
    let (cx, cy) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
    [cx - fw * 0.5, cy - fh * 0.5, cx + fw * 0.5, cy + fh * 0.5]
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

/// What a layer's image inherits from `carry`'s plan: the predecessor's
/// image for the same layer + file (if any), the playhead offset that
/// keeps its position, and the playhead now.
fn image_target<'p>(
    carry: Carry<'p>,
    layer_id: &str,
    path: &Path,
    param: &ImageParam,
    clock_sec: f64,
) -> (Option<&'p LayerImage>, f64, f64) {
    let rate = param.rate;
    let prev = carry
        .plan()
        .and_then(|p| p.images.iter().find(|i| i.layer_id == layer_id && i.path == path));
    let fresh = if param.restart { -clock_sec * rate as f64 } else { 0.0 };
    let offset_sec = prev.map_or(fresh, |i| i.raw_playhead(clock_sec) - clock_sec * rate as f64);
    (prev, offset_sec, clock_sec * rate as f64 + offset_sec)
}

/// C5: open, in parallel, every image `PassPlan::build` would otherwise
/// open one by one on the render thread — each layer's image that its
/// `carry` doesn't hand on as a live stream. Indexed by layer; `None` for
/// a layer with nothing to open (or whose effect/params don't resolve —
/// `build` reports that, or falls back to opening in line).
fn open_new_images(
    gpu: &GpuContext,
    scene: &SceneFile,
    pack: &LoadedPack,
    registry: &EffectRegistry,
    scene_dir: &Path,
    carry: Carry<'_>,
    clock_sec: f64,
) -> Vec<Option<Result<ImageSource>>> {
    let mut slots: Vec<Option<Result<ImageSource>>> = run_order(scene).iter().map(|_| None).collect();
    let jobs = image_jobs(scene, pack, registry, scene_dir, carry, clock_sec);
    if jobs.is_empty() {
        return slots;
    }
    let (index, jobs): (Vec<usize>, Vec<(PathBuf, f64, ClipWindow)>) = jobs.into_iter().unzip();
    for (bi, r) in index.into_iter().zip(ImageSource::open_many(gpu, &jobs)) {
        slots[bi] = Some(r);
    }
    slots
}

/// What a [`Carry::Fresh`] build of `scene` would open, as (run entry, job), for a
/// caller that opens them elsewhere and hands them to [`PassPlan::build_opened`].
pub fn fresh_image_jobs(
    scene: &SceneFile,
    pack: &LoadedPack,
    registry: &EffectRegistry,
    scene_dir: &Path,
) -> Vec<(usize, (PathBuf, f64, ClipWindow))> {
    image_jobs(scene, pack, registry, scene_dir, Carry::Fresh, 0.0)
}

fn image_jobs(
    scene: &SceneFile,
    pack: &LoadedPack,
    registry: &EffectRegistry,
    scene_dir: &Path,
    carry: Carry<'_>,
    clock_sec: f64,
) -> Vec<(usize, (PathBuf, f64, ClipWindow))> {
    let run = run_order(scene);
    let mut jobs: Vec<(usize, (PathBuf, f64, ClipWindow))> = Vec::new();
    for (bi, entry) in run.iter().enumerate().filter(|(_, e)| !e.fed) {
        let layer = &entry.spec;
        let Ok(def) = resolve_effect_def(layer, registry) else { continue };
        let Ok(resolved) = LayerEffect::from_params(def, &layer.params) else { continue };
        let Some(param) = layer_image(&resolved, pack, &layer.id).filter(|p| p.feed.is_none()) else { continue };
        let path = scene_dir.join(&param.clip);
        let (prev, _, playhead) = image_target(carry, &layer.id, &path, &param, clock_sec);
        if !matches!((carry, prev), (Carry::Replace(_), Some(_))) {
            jobs.push((bi, (path, playhead, param.window)));
        }
    }
    jobs
}

/// What a layer's `image` input reads: the scene's param, else the descriptor's
/// default. The surface default is an absolute path: the pack need not sit under
/// the scene dir, and `pack_dir` is relative to the cwd when the scene path is
/// (`scene_dir.join` keeps an absolute path as it is).
fn layer_image(resolved: &LayerEffect, pack: &LoadedPack, layer_id: &str) -> Option<ImageParam> {
    if let Some(param) = &resolved.image {
        return Some(param.clone());
    }
    let wants_surface = resolved.def.inputs.iter().any(|i| {
        matches!(i, crate::effects::InputSlot::Image { default: Some(ImageDefault::Surface), .. })
    });
    if !wants_surface {
        return None;
    }
    let manifest = &pack.manifest;
    let Some(file) = manifest.surface_lit.as_ref().or(manifest.surface.as_ref()) else {
        log::warn!("layer {layer_id:?}: reads the surface photo, but its pack has none");
        return None;
    };
    let clip = std::path::absolute(pack.pack_dir.join(file)).ok()?;
    ImageParam::parse(&serde_json::json!({
        "clip": clip.to_string_lossy(), "placement": "canvas", "fit": "stretch",
    }))
    .map_err(|e| log::warn!("layer {layer_id:?}: surface photo: {e:#}"))
    .ok()
}

/// The pack's depth map, by convention rather than a `pack.json` field: show
/// setup adds it once its depth job lands, possibly after the pack was built,
/// and a plan build is the moment that notices (the manifest is read at boot).
pub const DEPTH_FILE: &str = "depth.png";

/// Make sure the pipeline for this effect is compiled. Returns the cache
/// key + effect_id the pass should set in its uniform.
fn ensure_pipeline(gpu: &mut GpuContext, def: &EffectDef) -> Result<(String, u32)> {
    match &def.kind {
        EffectKind::BuiltIn { effect_id } => {
            Ok((BUILTIN_PIPELINE_KEY.to_string(), *effect_id))
        }
        EffectKind::User {
            pipeline_key,
            wgsl,
            source_path: _,
        } => {
            if !gpu.pipeline_cache.contains_key(pipeline_key) {
                gpu.upsert_user_pipeline(pipeline_key, wgsl)
                    .map_err(|e| anyhow!("compiling effect {:?}: {e:#}", def.name))?;
                log::info!("compiled user effect pipeline {:?}", pipeline_key);
            }
            // effect_id is irrelevant for user shaders — the user effect()
            // function has its own behaviour. We still pass 0 so the uniform
            // has a defined value.
            Ok((pipeline_key.clone(), 0))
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::drivers::SliderBank;
    use crate::osc::AudioFeatures;

    /// A one-region 64×32 pack in a fresh temp dir.
    fn test_pack() -> LoadedPack {
        let dir = std::env::temp_dir().join(format!(
            "wzrd-compositor-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        image::GrayImage::from_pixel(64, 32, image::Luma([255]))
            .save(dir.join("a.png"))
            .unwrap();
        std::fs::write(
            dir.join("pack.json"),
            r#"{"version":1,"projector_resolution":[64,32],"regions":[{"id":"a","mask":"a.png"}]}"#,
        )
        .unwrap();
        LoadedPack::load(&dir).unwrap()
    }

    /// An effect whose image input defaults to the surface draws the pack's lit
    /// photo over the whole canvas with nothing in the scene, its dark surface if
    /// the pack has no lit one, and a scene `image` param still wins.
    #[test]
    fn surface_default_binds_the_packs_photo() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no adapter — skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!("wzrd-surface-default-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::GrayImage::from_pixel(64, 32, image::Luma([255])).save(dir.join("a.png")).unwrap();
        for name in ["surface.png", "surface_lit.png", "other.png"] {
            image::RgbaImage::from_pixel(16, 16, image::Rgba([9, 9, 9, 255])).save(dir.join(name)).unwrap();
        }
        let manifest = |lit: &str| {
            format!(r#"{{"version":1,"projector_resolution":[64,32],"surface":"surface.png",{lit}"regions":[{{"id":"a","mask":"a.png"}}]}}"#)
        };
        let registry = EffectRegistry::new(Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../library/effects")));
        let scene = |params: &str| {
            SceneFile::parse(&format!(
                r#"{{"version":1,"pack":".","layers":[{{"id":"w","select":{{"region":"a"}},"effect":"surfaceWarp","params":{params}}}]}}"#
            ))
            .unwrap()
        };
        let mut bound = |manifest_json: String, params: &str| {
            std::fs::write(dir.join("pack.json"), manifest_json).unwrap();
            let pack = LoadedPack::load(&dir).unwrap();
            let plan = PassPlan::build(&mut gpu, &pack, &scene(params), &registry, &dir, Carry::Fresh).unwrap();
            let name = plan.images[0].path.file_name().unwrap().to_string_lossy().into_owned();
            (name, plan.layer_passes[0].image.unwrap().1)
        };

        let canvas = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(bound(manifest(r#""surface_lit":"surface_lit.png","#), "{}"), ("surface_lit.png".into(), canvas));
        assert_eq!(bound(manifest(""), "{}"), ("surface.png".into(), canvas));
        // `tint` is retired but stays declared: shows saved with it must still load.
        assert_eq!(bound(manifest(""), r##"{"tint":"#ff0000"}"##), ("surface.png".into(), canvas));
        let explicit = r#"{"image":{"clip":"other.png","placement":"canvas","fit":"stretch"}}"#;
        assert_eq!(bound(manifest(r#""surface_lit":"surface_lit.png","#), explicit).0, "other.png");

        // The dark photo (`surface_dark`, `sample_image_alt`): whenever the pack has
        // both photos, on every layer, whatever its `image` (surface reads S3).
        let mut alt = |manifest_json: String, params: &str| {
            std::fs::write(dir.join("pack.json"), manifest_json).unwrap();
            let pack = LoadedPack::load(&dir).unwrap();
            PassPlan::build(&mut gpu, &pack, &scene(params), &registry, &dir, Carry::Fresh).unwrap();
            gpu.surface.flags().bundle.dark
        };
        assert!(alt(manifest(r#""surface_lit":"surface_lit.png","#), "{}"));
        assert!(!alt(manifest(""), "{}"));
        assert!(alt(manifest(r#""surface_lit":"surface_lit.png","#), explicit));
    }

    /// Offscreen device for plan/clip tests; `None` (skip) without an
    /// adapter or without BC (HAP) support.
    pub(crate) fn test_gpu() -> Option<GpuContext> {
        let pack = test_pack();
        let gpu = pollster::block_on(GpuContext::new_offscreen(64, 32, None, &pack, false, false)).ok()?;
        gpu.bc_supported.then_some(gpu)
    }

    fn clip_scene(file: &str, rate: f32) -> SceneFile {
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(file);
        SceneFile::parse(&format!(
            r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},
               "effect":"videoClip","params":{{"image":{{"clip":{clip:?},"rate":{rate}}}}}}}]}}"#
        ))
        .unwrap()
    }

    fn clip_scene_with(file: &str, image: &str) -> SceneFile {
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(file);
        SceneFile::parse(&format!(
            r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},
               "effect":"videoClip","params":{{"image":{{"clip":{clip:?},{image}}}}}}}]}}"#
        ))
        .unwrap()
    }

    /// `clip.energy` reads the curve at the source layer's own playhead (a rate
    /// shows up as time running faster), keeps going while the source is muted,
    /// and reads 0 with nothing on its target. A target the pack doesn't have
    /// also warns; a stopped clip is normal and doesn't.
    #[test]
    fn clip_energy_follows_the_targets_playhead() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let pack = test_pack();
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = |t: f32| FrameContext {
            elapsed_sec: t,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hap.mov");
        let scene = |target: &str, source: Option<f32>| {
            let source = source.map_or(String::new(), |rate| {
                format!(
                    r#"{{"id":"c","select":{{"region":"a"}},"effect":"videoClip","params":{{"image":{{"clip":{clip:?},"rate":{rate}}}}}}},"#
                )
            });
            SceneFile::parse(&format!(
                r#"{{"version":1,"pack":"pack","layers":[{source}{{"id":"f","select":{{"region":"a"}},"effect":"flash",
                   "params":{{"envelope":{{"driver":"clip.energy","target":"{target}"}}}}}}]}}"#
            ))
            .unwrap()
        };
        let dir = Path::new("/");
        let envelope = crate::clip_envelope::envelope_for(&clip);
        let start = std::time::Instant::now();
        while !envelope.is_ready() {
            assert!(start.elapsed().as_secs() < 10, "scan never landed");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let mut build = |s: SceneFile| PassPlan::build(&mut gpu, &pack, &s, &registry, dir, Carry::Fresh).unwrap();
        let mut normal = build(scene("a", Some(1.0)));
        let mut fast = build(scene("a", Some(2.0)));
        let mut silent = build(scene("a", None));
        let mut wrong = build(scene("nope", Some(1.0)));
        drop(build);
        let read = |plan: &PassPlan, ctx: &FrameContext| {
            let pass = plan.layer_passes.iter().find(|p| p.layer_id == "f").unwrap();
            pass.scalars[pass.scalar_names.iter().position(|n| n == "envelope").unwrap()].eval(ctx)
        };
        let mut distinct = std::collections::HashSet::new();
        for t in [0.25f32, 0.5, 0.75] {
            normal.tick(&gpu, &ctx(2.0 * t), &overrides, true);
            fast.tick(&gpu, &ctx(t), &overrides, true);
            let (a, b) = (read(&normal, &ctx(2.0 * t)), read(&fast, &ctx(t)));
            assert!((a - b).abs() < 1e-5, "at {t}: rate 1 reads {a}, rate 2 reads {b}");
            distinct.insert((a * 1e4) as i32);
        }
        assert!(distinct.len() > 1, "not vacuous: the curve moves over the clip");

        // A full-clip loop's raw playhead keeps counting past the clip's end
        // (2 s here): the second time round reads the same as the first.
        normal.tick(&gpu, &ctx(0.5), &overrides, true);
        let first = read(&normal, &ctx(0.5));
        normal.tick(&gpu, &ctx(4.5), &overrides, true);
        assert!((first - read(&normal, &ctx(4.5))).abs() < 1e-5, "looped: {first} vs {}", read(&normal, &ctx(4.5)));

        // Muted: its stream doesn't decode, the curve still moves on.
        overrides.set("c", LAYER_MUTE, 1.0);
        normal.tick(&gpu, &ctx(0.25), &overrides, true);
        let muted = read(&normal, &ctx(0.25));
        overrides.clear("c", LAYER_MUTE);
        normal.tick(&gpu, &ctx(0.25), &overrides, true);
        assert_eq!(muted, read(&normal, &ctx(0.25)));

        silent.tick(&gpu, &ctx(0.5), &overrides, true);
        assert_eq!(read(&silent, &ctx(0.5)), 0.0);
        assert!(silent.warnings.is_empty(), "{:?}", silent.warnings);
        wrong.tick(&gpu, &ctx(0.5), &overrides, true);
        assert_eq!(read(&wrong, &ctx(0.5)), 0.0);
        assert!(wrong.warnings.iter().any(|w| w.contains("nope")), "{:?}", wrong.warnings);
    }

    /// `live.setParam`: a dial rewired in place reads the new source on the
    /// very plan that's playing, and a `clip.energy` route gets its clip wired
    /// exactly as a plan built with that scene would.
    #[test]
    fn set_scalar_rewires_a_dial_on_the_running_plan() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let pack = test_pack();
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = FrameContext {
            elapsed_sec: 0.5,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hap.mov");
        let envelope = crate::clip_envelope::envelope_for(&clip);
        let start = std::time::Instant::now();
        while !envelope.is_ready() {
            assert!(start.elapsed().as_secs() < 10, "scan never landed");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let scene = |value: &str| {
            SceneFile::parse(&format!(
                r#"{{"version":1,"pack":"pack","layers":[
                   {{"id":"c","select":{{"region":"a"}},"effect":"videoClip","params":{{"image":{{"clip":{clip:?}}}}}}},
                   {{"id":"f","select":{{"region":"a"}},"effect":"flash","params":{{"envelope":{value}}}}}]}}"#
            ))
            .unwrap()
        };
        let energy = r#"{"driver":"clip.energy","target":"a"}"#;
        let dir = Path::new("/");
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene("0.25"), &registry, dir, Carry::Fresh).unwrap();
        let mut built = PassPlan::build(&mut gpu, &pack, &scene(energy), &registry, dir, Carry::Fresh).unwrap();
        let read = |plan: &PassPlan, ctx: &FrameContext| {
            let pass = plan.layer_passes.iter().find(|p| p.layer_id == "f").unwrap();
            pass.scalars[pass.scalar_names.iter().position(|n| n == "envelope").unwrap()].eval(ctx)
        };
        let parse = |json: &str| ScalarValue::parse(&serde_json::from_str(json).unwrap()).unwrap();
        let mut warnings = Vec::new();

        let mapped = parse(r#"{"driver":"const","value":1,"range":[0.2,0.8]}"#);
        assert!(plan.set_scalar("f", "envelope", &mapped, &pack, &mut warnings));
        assert!((read(&plan, &ctx) - 0.8).abs() < 1e-6);

        assert!(plan.set_scalar("f", "envelope", &parse(energy), &pack, &mut warnings));
        plan.tick(&gpu, &ctx, &overrides, true);
        built.tick(&gpu, &ctx, &overrides, true);
        assert!(read(&built, &ctx) > 0.0, "not vacuous: the clip has energy here");
        assert_eq!(read(&plan, &ctx), read(&built, &ctx));

        assert!(!plan.set_scalar("f", "nope", &mapped, &pack, &mut warnings));
        assert!(!plan.set_scalar("nope", "envelope", &mapped, &pack, &mut warnings));
    }

    /// A deck clip's `restart` + trim: triggered, it starts at its in point
    /// wherever the clock is, and is on screen at once (the frame it opens on
    /// is inside the window). A trim edit never moves it off the running
    /// stream; TAKE's mirror keeps its position.
    #[test]
    fn a_restart_clip_starts_at_its_in_point_and_stays_inside_its_trim() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let pack = test_pack();
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = |t: f32| FrameContext {
            elapsed_sec: t,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let dir = Path::new("/");
        // 2 s clip; `a` plays another file first, so the clock is at 7 s when `b` is triggered.
        let mut a = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
        a.tick(&gpu, &ctx(7.0), &overrides, true);

        let trimmed = r#""rate":1,"restart":true,"in":0.5,"out":1.0"#;
        let mut b = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", trimmed), &registry, dir, Carry::Replace(&a)).unwrap();
        assert!((b.images[0].playhead(7.0) - 1.0).abs() < 1e-6, "in point: {}", b.images[0].playhead(7.0));
        assert!(b.images[0].current, "opens on a frame inside its window");
        b.tick(&gpu, &ctx(7.0), &overrides, true);
        assert!((b.images[0].playhead(7.5) - 1.5).abs() < 1e-6);
        assert!((b.images[0].playhead(8.0) - 1.0).abs() < 1e-6, "wraps at the out point");

        // Widening the trim on the playing clip: same stream, raw playhead held.
        let wider = r#""rate":1,"restart":true,"in":0.25,"out":1.0"#;
        let c = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", wider), &registry, dir, Carry::Replace(&b)).unwrap();
        assert!(Arc::ptr_eq(&b.images[0].source, &c.images[0].source));
        assert!((c.images[0].playhead(7.5) - 1.0).abs() < 1e-6, "{}", c.images[0].playhead(7.5));

        // The other leg opens its own stream at the same position.
        let d = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", wider), &registry, dir, Carry::Mirror(&c)).unwrap();
        assert!(!Arc::ptr_eq(&c.images[0].source, &d.images[0].source));
        assert!((d.images[0].playhead(7.5) - c.images[0].playhead(7.5)).abs() < 1e-6);
    }

    /// The clip-continuity rule (`Carry`): a same-leg rebuild hands the very
    /// stream on, a rate edit holds the position, a cross-leg mirror opens
    /// its own stream at the same position.
    #[test]
    fn rebuilds_carry_clips_without_reopening_or_jumping() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let pack = test_pack();
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = |t: f32| FrameContext {
            elapsed_sec: t,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let dir = Path::new("/");

        let mut a = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
        a.tick(&gpu, &ctx(1.0), &overrides, true);
        assert!(a.images[0].current && a.clips_ready());

        // Same leg, rate 1 → 2 at t = 1 s: same stream, playhead still 1 s.
        let b = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 2.0), &registry, dir, Carry::Replace(&a)).unwrap();
        assert!(Arc::ptr_eq(&a.images[0].source, &b.images[0].source));
        assert!((b.images[0].playhead(1.0) - 1.0).abs() < 1e-9);
        assert!((b.images[0].playhead(1.5) - 2.0).abs() < 1e-9); // then 2× on
        assert!(b.images[0].current, "carried clip binds on the first frame");

        // Other leg: own stream, same position, current from the start.
        let c = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 2.0), &registry, dir, Carry::Mirror(&b)).unwrap();
        assert!(!Arc::ptr_eq(&b.images[0].source, &c.images[0].source));
        assert!((c.images[0].playhead(1.0) - 1.0).abs() < 1e-9);
        assert!(c.images[0].current);

        // A different file on the layer is a new clip: its own stream on
        // the stateless playhead (clock × rate), still current at once.
        let d = PassPlan::build(&mut gpu, &pack, &clip_scene("hap_q.mov", 2.0), &registry, dir, Carry::Replace(&b)).unwrap();
        assert!(!Arc::ptr_eq(&b.images[0].source, &d.images[0].source));
        assert!((d.images[0].playhead(1.0) - 2.0).abs() < 1e-9);
        assert!(d.images[0].current);
    }

    /// A clip whose upload lands this frame binds **this** frame (unmute,
    /// TAKE, a stream waking from idle): `tick` judges it before the
    /// upload and writes the pass unbound; `encode_uploads` makes it
    /// current and patches the slot, so the composite in the same submit
    /// samples it. While it isn't current it stays unbound (dark).
    #[test]
    fn a_clip_binds_on_the_frame_its_upload_makes_it_current() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let pack = test_pack();
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = |t: f32| FrameContext {
            elapsed_sec: t,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        // 32 frames at 16 fps: a 1 s jump is half the loop away.
        let scene = clip_scene("hap_long.mov", 1.0);
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Fresh).unwrap();
        let bound = |plan: &PassPlan| {
            let at = plan.layer_passes[0].slot * plan.uniform_stride;
            let p: LayerParamsGpu =
                bytemuck::pod_read_unaligned(&plan.uniform_bytes[at..at + std::mem::size_of::<LayerParamsGpu>()]);
            p.image_meta[0] != 0.0
        };
        // The texture holds the open frame (0); the playhead jumps to frame
        // 16 with a small last step, so it reads as not current.
        plan.tick(&gpu, &ctx(0.99), &overrides, true);
        plan.tick(&gpu, &ctx(1.0), &overrides, true);
        assert!(!plan.images[0].current && !bound(&plan) && !plan.clips_ready());
        let unbound = render_composite(&gpu, &plan);

        for _ in 0..500 {
            plan.tick(&gpu, &ctx(1.0), &overrides, true);
            assert!(!plan.images[0].current, "only an upload makes it current");
            assert!(!bound(&plan));
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            plan.encode_uploads(&gpu, &mut enc);
            gpu.queue.submit(Some(enc.finish()));
            plan.after_submit();
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            if plan.images[0].current {
                assert!(bound(&plan), "the slot is patched on the upload frame");
                assert!(plan.clips_ready());
                assert!(
                    render_composite(&gpu, &plan) != unbound,
                    "the same frame's composite samples the clip"
                );
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("the decoder never delivered the wanted frame");
    }

    #[test]
    fn fit_modes_resize_into_the_box() {
        let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5);
        let target = [0.0, 0.0, 1.0, 1.0];
        // A square image in a 2:1 box.
        assert!(close(fit_uv(ImageFit::Fill, target, (100, 100), (200, 100)), [0.0, -0.5, 1.0, 1.5]));
        assert!(close(fit_uv(ImageFit::Stretch, target, (100, 100), (200, 100)), target));
        assert!(close(fit_uv(ImageFit::Original, target, (50, 50), (200, 100)), [0.375, 0.25, 0.625, 0.75]));
    }

    #[test]
    fn placement_picks_the_box_and_transforms_apply_after_the_fit() {
        let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5);
        let source_box = [0.0, 0.0, 1.0, 1.0];
        let bbox = [0.25, 0.25, 0.75, 0.75];
        let place = ImagePlace {
            placement: ImagePlacement::Bounds,
            fit: ImageFit::Stretch,
            zoom: 1.0,
            pan: [0.0, 0.0],
            flip_h: false,
            flip_v: false,
        };
        let canvas = (100, 100);
        // `bounds` is the tight rectangle, not the padded render frame.
        assert!(close(image_box(place, source_box, bbox, (10, 10), canvas), bbox));
        let region = ImagePlace { placement: ImagePlacement::Region, ..place };
        assert!(close(image_box(region, source_box, bbox, (10, 10), canvas), source_box));
        // Zoom around the centre, pan in units of the box.
        let zoomed = ImagePlace { zoom: 2.0, pan: [0.5, 0.0], ..place };
        assert!(close(image_box(zoomed, source_box, bbox, (10, 10), canvas), [0.25, 0.0, 1.25, 1.0]));
        // A flip inverts the rect; `with_image` keeps the scale signed.
        let flipped = ImagePlace { flip_h: true, ..place };
        let b = image_box(flipped, source_box, bbox, (10, 10), canvas);
        assert!(close(b, [0.75, 0.25, 0.25, 0.75]));
        let gpu = <crate::gpu::LayerParamsGpu as bytemuck::Zeroable>::zeroed().with_image(b, ImageEncoding::Rgba);
        assert!((gpu.image_meta[2] + 2.0).abs() < 1e-5, "{:?}", gpu.image_meta);
    }

    #[test]
    fn contain_fits_by_pixel_aspect_and_centres() {
        let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        // 16:9 clip on a 16:9 canvas fills it exactly.
        assert!(close(fit_uv(ImageFit::Contain, [0.0, 0.0, 1.0, 1.0], (1920, 1080), (1920, 1080)), [0.0, 0.0, 1.0, 1.0]));
        // Square clip on a 2:1 canvas → pillarboxed, centred.
        assert!(close(fit_uv(ImageFit::Contain, [0.0, 0.0, 1.0, 1.0], (100, 100), (200, 100)), [0.25, 0.0, 0.75, 1.0]));
        // 9:16 clip into a 200×400 px box (on a 400×400 canvas): the box
        // (1:2) is narrower than the clip (0.5625) → full width, height
        // 200 / 0.5625 = 355.6 px, centred.
        let h = 200.0 / 0.5625 / 400.0;
        let b = fit_uv(ImageFit::Contain, [0.25, 0.0, 0.75, 1.0], (9, 16), (400, 400));
        assert!(close(b, [0.25, 0.5 - h / 2.0, 0.75, 0.5 + h / 2.0]), "{b:?}");
        // A 100×400 box (1:4) is narrower still → full width, centred.
        let b = fit_uv(ImageFit::Contain, [0.0, 0.0, 0.25, 1.0], (9, 16), (400, 400));
        let h = 100.0 / 0.5625 / 400.0;
        assert!(close(b, [0.0, 0.5 - h / 2.0, 0.25, 0.5 + h / 2.0]), "{b:?}");
        // 9:16 clip into a wide 400×200 box → full height, width 112.5 px.
        let b = fit_uv(ImageFit::Contain, [0.0, 0.25, 1.0, 0.75], (9, 16), (400, 400));
        let w = 200.0 * 0.5625 / 400.0;
        assert!(close(b, [0.5 - w / 2.0, 0.25, 0.5 + w / 2.0, 0.75]), "{b:?}");
        // Wide clip into a tall box → letterboxed vertically.
        let b = fit_uv(ImageFit::Contain, [0.0, 0.0, 0.5, 1.0], (16, 9), (400, 400));
        assert!(close(b, [0.0, 0.5 - 56.25 / 400.0, 0.5, 0.5 + 56.25 / 400.0]), "{b:?}");
    }

    /// Read the live composite back (Rgba16Float bytes) after encoding
    /// `plan`'s composite pass on its own.
    pub(crate) fn render_composite(gpu: &GpuContext, plan: &PassPlan) -> Vec<u8> {
        let (w, h) = (gpu.composite_width, gpu.composite_height);
        let row = w * 8;
        assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0, "pick an aligned test width");
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scissor test readback"),
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        plan.encode_stages(gpu, &mut enc, &mut None);
        plan.encode_composite(gpu, &mut enc, &gpu.composite_view, None);
        enc.copy_texture_to_buffer(
            gpu.composite_texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        gpu.queue.submit(Some(enc.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let bytes = buf.slice(..).get_mapped_range().expect("buffer is mapped").to_vec();
        bytes
    }

    /// §2.4 output bounds, proven on every shipped effect: with each
    /// region pass scissored to its padded mask support the composite is
    /// **bit-identical** to the same plan drawn full-canvas. Masks cover a
    /// soft edge with a faint tail past the >=128 bbox, a region touching
    /// the canvas border, a thin diagonal (low bbox fill) and an all-zero
    /// mask (its pass is skipped).
    #[test]
    fn region_scissor_is_bit_identical_for_every_shipped_effect() {
        let (w, h) = (128u32, 64u32);
        let dir = std::env::temp_dir().join(format!("wzrd-scissor-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mask = |name: &str, f: &dyn Fn(f32, f32) -> u8| {
            image::GrayImage::from_fn(w, h, |x, y| image::Luma([f(x as f32, y as f32)]))
                .save(dir.join(format!("{name}.png")))
                .unwrap();
        };
        mask("soft", &|x, y| {
            let d = ((x - 40.0).powi(2) + (y - 24.0).powi(2)).sqrt();
            if d < 14.0 { ((254.0 * (1.0 - d / 14.0)) as u8).saturating_add(1) } else if d < 18.0 { 1 } else { 0 }
        });
        mask("edge", &|x, y| if x >= 112.0 && y < 20.0 { 255 } else { 0 });
        mask("diag", &|x, y| if y >= 30.0 && (x - 2.0 * y + 10.0).abs() < 2.0 { 200 } else { 0 });
        mask("empty", &|_, _| 0);
        std::fs::write(
            dir.join("pack.json"),
            r#"{"version":1,"projector_resolution":[128,64],"regions":[
                {"id":"soft","mask":"soft.png","tags":["t"]},
                {"id":"edge","mask":"edge.png","tags":["t"]},
                {"id":"diag","mask":"diag.png","tags":["t"]},
                {"id":"empty","mask":"empty.png","tags":["t"]}]}"#,
        )
        .unwrap();
        image::RgbaImage::from_fn(32, 24, |x, y| image::Rgba([(x * 8) as u8, (y * 10) as u8, 180, 200 + y as u8]))
            .save(dir.join("still.png"))
            .unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(w, h, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = FrameContext {
            elapsed_sec: 1.37,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let hap_q = root.join("tests/fixtures/hap_q.mov");
        let mut cases: Vec<(EffectRegistry, String, String)> = Vec::new();
        for fx_dir in [None, Some(root.join("../library/effects")), Some(root.join("examples/effects"))] {
            let reg = EffectRegistry::new(fx_dir.clone());
            let mut names: Vec<String> = reg
                .effects
                .iter()
                .filter(|(_, d)| fx_dir.is_none() == matches!(d.kind, EffectKind::BuiltIn { .. }))
                .map(|(n, _)| n.clone())
                .collect();
            names.sort();
            for n in names {
                cases.push((EffectRegistry::new(fx_dir.clone()), n.clone(), "still.png".into()));
                // HAP Q (scaled YCoCg) through the image path, where BC exists.
                if gpu.bc_supported && matches!(n.as_str(), "edgeGlow" | "waveWarp") {
                    cases.push((EffectRegistry::new(fx_dir.clone()), n, hap_q.display().to_string()));
                }
            }
        }
        assert!(cases.len() >= 5 + 15 + 8, "expected every shipped effect, got {}", cases.len());

        let (mut lit, mut bounded) = (0, 0);
        for (registry, name, clip) in &cases {
            let def = registry.resolve_named(name).unwrap();
            let has_image = def.inputs.iter().any(|i| matches!(i, crate::effects::InputSlot::Image { .. }));
            let params = if has_image {
                serde_json::json!({ "image": { "clip": clip } })
            } else {
                serde_json::json!({})
            };
            let scene = SceneFile::parse(
                &serde_json::json!({
                    "version": 1, "pack": "pack",
                    "layers": [{ "id": "b", "select": { "group": "t" }, "effect": name, "params": params }]
                })
                .to_string(),
            )
            .unwrap();
            let mut plan = PassPlan::build(&mut gpu, &pack, &scene, registry, &dir, Carry::Fresh)
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert!(plan.warnings.is_empty(), "{name}: {:?}", plan.warnings);
            plan.tick(&gpu, &ctx, &overrides, true);
            let scissored = render_composite(&gpu, &plan);
            let n = plan.layer_passes.iter().filter(|p| p.scissor.is_some()).count();
            assert!(n == 0 || n == plan.layer_passes.len(), "{name}: bounds are per effect");
            assert_eq!(n == 0, def.bounds == Bounds::Canvas, "{name}: scissor follows bounds");
            bounded += (n > 0) as usize;
            for p in &mut plan.layer_passes {
                p.scissor = None;
            }
            let full = render_composite(&gpu, &plan);
            let diff = scissored.chunks(2).zip(full.chunks(2)).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "{name} ({clip}): {diff} channels differ between scissored and full-canvas");
            lit += full.iter().any(|&b| b != 0) as usize;
        }
        std::fs::remove_dir_all(&dir).ok();
        // Not vacuous: nearly everything drew light, nearly everything is bounded.
        assert!(lit * 4 >= cases.len() * 3, "only {lit}/{} effects lit any pixel", cases.len());
        assert!(bounded + 1 >= cases.len(), "only {bounded}/{} effects region-bounded", cases.len());
    }

    /// A pack's `depth.png` reaches every effect as `sample_depth`, as one linear
    /// channel (a 16-bit file too), `depth_bound()` says whether there is one, and a
    /// plan rebuild notices it arriving or leaving (show setup adds it late).
    #[test]
    fn pack_depth_map_reaches_sample_depth() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no adapter — skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!("wzrd-depth-{}", std::process::id()));
        let fx = dir.join("effects").join("depthProbe");
        std::fs::create_dir_all(&fx).unwrap();
        image::GrayImage::from_pixel(64, 32, image::Luma([255])).save(dir.join("a.png")).unwrap();
        std::fs::write(
            dir.join("pack.json"),
            r#"{"version":1,"projector_resolution":[64,32],"regions":[{"id":"a","mask":"a.png"}]}"#,
        )
        .unwrap();
        std::fs::write(fx.join("descriptor.json"), r#"{"name":"depthProbe","inputs":[]}"#).unwrap();
        std::fs::write(
            fx.join("shader.wgsl"),
            "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    var v = 0.25;\n    if (depth_bound()) { v = sample_depth(uv); }\n    return vec4<f32>(v, v, v, 1.0) * mask;\n}\n",
        )
        .unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        let registry = EffectRegistry::new(Some(dir.join("effects")));
        let scene = SceneFile::parse(
            r#"{"version":1,"pack":".","layers":[{"id":"d","select":{"region":"a"},"effect":"depthProbe"}]}"#,
        )
        .unwrap();
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = FrameContext {
            elapsed_sec: 1.0,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let mut centre = || -> f32 {
            let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
            assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
            plan.tick(&gpu, &ctx, &overrides, true);
            let bytes = render_composite(&gpu, &plan);
            let at = 16 * (64 * 8) + 32 * 8;
            let bits = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            let (exp, frac) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023) / 1024.0);
            (1.0 + frac) * 2f32.powi(exp - 15)
        };
        assert!((centre() - 0.25).abs() < 1e-3, "no depth map: depth_bound() is false");
        image::ImageBuffer::<image::Luma<u16>, _>::from_pixel(16, 8, image::Luma([128 * 257]))
            .save(dir.join(DEPTH_FILE))
            .unwrap();
        let v = centre();
        assert!((v - 128.0 / 255.0).abs() < 5e-4, "16-bit depth 128·257 reads {v}, not 128/255 (linear, not sRGB, not 8-bit)");
        std::fs::remove_file(dir.join(DEPTH_FILE)).unwrap();
        assert!((centre() - 0.25).abs() < 1e-3, "a removed depth map unbinds on the next build");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `lit_dark` reaches the pack's second photo, raised to the lit one's brightness.
    #[test]
    fn surface_photos_blend_at_matched_brightness() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no adapter — skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!("wzrd-surface-alt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::GrayImage::from_pixel(64, 32, image::Luma([255])).save(dir.join("a.png")).unwrap();
        let photo = |name: &str, rgb: [u8; 3]| {
            image::RgbaImage::from_pixel(16, 16, image::Rgba([rgb[0], rgb[1], rgb[2], 255])).save(dir.join(name)).unwrap();
        };
        photo("surface_lit.png", [128, 128, 128]);
        photo("surface.png", [40, 10, 10]);
        std::fs::write(
            dir.join("pack.json"),
            r#"{"version":1,"projector_resolution":[64,32],"surface":"surface.png","surface_lit":"surface_lit.png","regions":[{"id":"a","mask":"a.png"}]}"#,
        )
        .unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        let registry = EffectRegistry::new(Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../library/effects")));
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = FrameContext {
            elapsed_sec: 1.0,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        // The photo straight: no warp, no compensation, no grade.
        let mut centre = |lit_dark: f32| -> [f32; 3] {
            let scene = SceneFile::parse(
                &serde_json::json!({
                    "version": 1, "pack": ".",
                    "layers": [{ "id": "w", "select": { "region": "a" }, "effect": "surfaceWarp", "params": {
                        "amount": 0.0, "compensate": 0.0, "gain": 1.0, "lit_dark": lit_dark
                    }}]
                })
                .to_string(),
            )
            .unwrap();
            let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
            assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
            plan.tick(&gpu, &ctx, &overrides, true);
            let bytes = render_composite(&gpu, &plan);
            // Rgba16Float: decode the positive half-floats of pixel (32, 16).
            let at = 16 * (64 * 8) + 32 * 8;
            std::array::from_fn(|c| {
                let bits = u16::from_le_bytes([bytes[at + c * 2], bytes[at + c * 2 + 1]]);
                let (exp, frac) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023) / 1024.0);
                (1.0 + frac) * 2f32.powi(exp - 15)
            })
        };
        let (lit, dark) = (centre(0.0), centre(1.0));
        std::fs::remove_dir_all(&dir).ok();
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!((lit[0] - lit[1]).abs() < 0.01, "lit is the grey photo: {lit:?}");
        assert!(dark[0] > dark[1] * 3.0, "dark is the red photo: {dark:?}");
        assert!((luma(dark) / luma(lit) - 1.0).abs() < 0.1, "same brightness: {lit:?} {dark:?}");
    }

    /// A 128×128 pack: `tl` lights the top-left quadrant at half value, `br`
    /// the bottom-right one at full value. The `whole` group's union is the
    /// canvas, itself a native aspect, so its box is exactly the canvas.
    fn merge_fixture(name: &str) -> (PathBuf, LoadedPack) {
        let dir = std::env::temp_dir().join(format!("wzrd-merge-test-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let quadrant = |file: &str, lit: u8, x: std::ops::Range<u32>, y: std::ops::Range<u32>| {
            image::GrayImage::from_fn(128, 128, |px, py| {
                image::Luma([if x.contains(&px) && y.contains(&py) { lit } else { 0 }])
            })
            .save(dir.join(file))
            .unwrap();
        };
        quadrant("tl.png", 128, 0..64, 0..64);
        quadrant("br.png", 255, 64..128, 64..128);
        image::RgbaImage::from_fn(32, 32, |x, _| image::Rgba([(x * 8) as u8, 255 - (x * 8) as u8, 60, 255]))
            .save(dir.join("gradient.png"))
            .unwrap();
        std::fs::write(
            dir.join("pack.json"),
            serde_json::json!({
                "version": 1, "projector_resolution": [128, 128],
                "regions": [
                    { "id": "br", "mask": "br.png", "z": 2 },
                    { "id": "tl", "mask": "tl.png", "z": 1 }
                ],
                "groups": [
                    { "id": "whole", "members": ["tl", "br"] },
                    { "id": "one", "members": ["tl"] }
                ]
            })
            .to_string(),
        )
        .unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        (dir, pack)
    }

    fn clip_layer(select: serde_json::Value, placement: &str) -> SceneFile {
        SceneFile::parse(
            &serde_json::json!({
                "version": 1, "pack": "pack",
                "layers": [{ "id": "b", "select": select, "effect": "videoClip",
                    "params": { "image": { "clip": "gradient.png", "placement": placement } } }]
            })
            .to_string(),
        )
        .unwrap()
    }

    fn inline_fx(body: &str, takes_image: bool) -> serde_json::Value {
        serde_json::json!({
            "inline": true,
            "wgsl": format!("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {body} }}"),
            "inputs": if takes_image { serde_json::json!([{ "name": "image", "type": "image" }]) } else { serde_json::json!([]) },
        })
    }

    /// Red channel of the composite at a pixel of a 128-wide `render_composite`.
    fn composite_rgb(bytes: &[u8], x: usize, y: usize) -> [f32; 3] {
        let at = y * (128 * 8) + x * 8;
        std::array::from_fn(|c| {
            let bits = u16::from_le_bytes([bytes[at + c * 2], bytes[at + c * 2 + 1]]);
            let (exp, frac) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023) / 1024.0);
            if exp == 0 { 0.0 } else { (1.0 + frac) * 2f32.powi(exp - 15) }
        })
    }

    fn stage_ctx<'a>(audio: &'a AudioFeatures, sliders: &'a SliderBank) -> FrameContext<'a> {
        FrameContext { elapsed_sec: 1.0, bpm: 120.0, beat_offset: 0.0, audio, sliders, audio_listen: 1.0 }
    }

    /// A generator through a clip effect: the generator paints its whole box unmasked
    /// (alpha 0 still reads as light), only the layer's own effect is cut to the
    /// region, and the stage itself never reaches the composite. A second stage reads
    /// the first's output.
    #[test]
    fn a_stage_feeds_the_layers_effect() {
        let (dir, pack) = merge_fixture("stage");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = stage_ctx(&audio, &sliders);
        let gen = inline_fx("return vec4<f32>(mask, 0.0, 0.0, 0.0);", false);
        let read = inline_fx("return sample_image(uv) * mask;", true);
        let swap = inline_fx("let c = sample_image(uv); return vec4<f32>(0.0, c.r, 0.0, c.a);", true);

        let mut render = |stages: serde_json::Value, select: serde_json::Value| {
            let scene = SceneFile::parse(
                &serde_json::json!({
                    "version": 1, "pack": "pack",
                    "layers": [{ "id": "fx", "select": select, "stages": stages, "effect": read }]
                })
                .to_string(),
            )
            .unwrap();
            let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
            assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
            plan.tick(&gpu, &ctx, &overrides, true);
            render_composite(&gpu, &plan)
        };

        // `tl`'s mask is half: one cut by the layer's effect, not two.
        let one = render(serde_json::json!([{ "id": "gen", "effect": gen }]), serde_json::json!({ "region": "tl" }));
        let lit = composite_rgb(&one, 32, 32);
        assert!(lit[0] > 0.4 && lit[0] < 0.6, "masked once: {lit:?}");
        assert_eq!(composite_rgb(&one, 96, 96)[0], 0.0, "nothing outside the region");

        // Without its stage the same effect has nothing to read.
        let none = render(serde_json::json!([]), serde_json::json!({ "region": "tl" }));
        assert_eq!(composite_rgb(&none, 32, 32)[0], 0.0);

        // Two stages, and a group lit member by member from one source.
        let two = render(
            serde_json::json!([{ "id": "gen", "effect": gen }, { "id": "swap", "effect": swap }]),
            serde_json::json!({ "group": "whole" }),
        );
        let (tl, br) = (composite_rgb(&two, 32, 32), composite_rgb(&two, 96, 96));
        assert!(tl[0] == 0.0 && tl[1] > 0.4 && tl[1] < 0.6, "the second stage read the first: {tl:?}");
        assert!(br[1] > 0.9, "each member reads the one source: {br:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A muted layer costs nothing upstream, and a layer that leaves its stage keeps
    /// it rendering for the fade (offscreen: the raw generator never shows).
    #[test]
    fn stages_run_only_for_a_reader_and_through_a_fade() {
        let (dir, pack) = merge_fixture("stage-fade");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = stage_ctx(&audio, &sliders);
        let gen = inline_fx("return vec4<f32>(1.0, 1.0, 1.0, 1.0);", false);
        let read = inline_fx("return sample_image(uv) * mask;", true);
        let scene = |stages: serde_json::Value| {
            SceneFile::parse(
                &serde_json::json!({
                    "version": 1, "pack": "pack",
                    "layers": [{ "id": "fx", "select": { "region": "br" }, "stages": stages, "effect": read }]
                })
                .to_string(),
            )
            .unwrap()
        };
        let with = scene(serde_json::json!([{ "id": "gen", "effect": gen }]));
        let mut a = PassPlan::build(&mut gpu, &pack, &with, &registry, &dir, Carry::Fresh).unwrap();
        a.tick(&gpu, &ctx, &overrides, true);
        assert_eq!(a.layer_passes[0].layer_id, "gen", "stages sort first");
        assert!(a.layer_passes[0].active);

        overrides.set("fx", LAYER_MUTE, 1.0);
        a.tick(&gpu, &ctx, &overrides, true);
        assert!(!a.layer_passes[0].active, "muted: the stage doesn't run");
        overrides.clear("fx", LAYER_MUTE);
        a.tick(&gpu, &ctx, &overrides, true);

        // The same output is handed on through an edit.
        let mut b = PassPlan::build(&mut gpu, &pack, &with, &registry, &dir, Carry::Replace(&a)).unwrap();
        assert!(Arc::ptr_eq(&a.images[0].source, &b.images[0].source), "an edit reallocates nothing");
        b.tick(&gpu, &ctx, &overrides, true);

        // Leaving the stage: a fade from its still-moving output, nothing composited raw.
        let without = scene(serde_json::json!([]));
        let mut c = PassPlan::build(&mut gpu, &pack, &without, &registry, &dir, Carry::Replace(&b)).unwrap();
        c.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut b, ClipFadeSpec { seconds: 10.0, mode: 0 });
        assert_eq!(c.retiring.len(), 1);
        assert!(c.retiring[0].plan.stages_only);
        c.tick(&gpu, &ctx, &overrides, true);
        c.tick(&gpu, &ctx, &overrides, true);
        assert!(c.retiring[0].plan.layer_passes[0].active, "the old stage still runs");
        let bytes = render_composite(&gpu, &c);
        let r = composite_rgb(&bytes, 96, 96)[0];
        assert!(r > 0.5, "mid-fade the old source still shows: {r}");
        assert_eq!(composite_rgb(&bytes, 32, 32)[0], 0.0, "and never raw, outside the region");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// G4: every pass of a merged layer reads the same frame (union bbox,
    /// area-weighted centroid, joint seed, index 0 of 1, shared image box) but
    /// still masks and scissors to its own region, in its own `z` order. On
    /// one member it changes nothing.
    #[test]
    fn merged_passes_share_a_frame_but_keep_own_slice_and_scissor() {
        let (dir, pack) = merge_fixture("frame");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let group = serde_json::json!({ "group": "whole", "merge": true });
        let plan = PassPlan::build(&mut gpu, &pack, &clip_layer(group, "region"), &registry, &dir, Carry::Fresh).unwrap();

        let [tl, br] = [&plan.layer_passes[0], &plan.layer_passes[1]];
        assert_eq!((tl.slice, tl.z, br.slice, br.z), (1, 1, 0, 2));
        assert_eq!(tl.scissor, Some([0, 0, 66, 66]));
        assert_eq!(br.scissor, Some([62, 62, 66, 66]));
        for pass in [tl, br] {
            let id = pass.identity;
            assert_eq!(id.region_seed, seed01("br,tl"), "sorted member ids, whatever the group's order");
            assert_eq!((id.region_index, id.region_count), (0, 1));
            assert_eq!(id.bbox_uv, [0.0, 0.0, 1.0, 1.0]);
            // Own centroids 31.5 and 95.5 of 128; `br` holds 255/383 of the
            // mask weight.
            let centroid = (31.5 + 64.0 * 255.0 / 383.0) / 128.0;
            assert!((id.centroid_uv[0] - centroid).abs() < 1e-5, "{:?}", id.centroid_uv);
            assert!((id.centroid_uv[1] - centroid).abs() < 1e-5, "{:?}", id.centroid_uv);
            assert_eq!(pass.image.unwrap().1, [0.0, 0.0, 1.0, 1.0]);
            assert_eq!(pass.sibling_count, 2, "the rack's affects count stays the region count");
        }

        // One member: exactly the plain layer.
        let merged = serde_json::json!({ "group": "one", "merge": true });
        let plain = serde_json::json!({ "group": "one" });
        let merged = PassPlan::build(&mut gpu, &pack, &clip_layer(merged, "region"), &registry, &dir, Carry::Fresh).unwrap();
        let plain = PassPlan::build(&mut gpu, &pack, &clip_layer(plain, "region"), &registry, &dir, Carry::Fresh).unwrap();
        let (a, b) = (&merged.layer_passes[0], &plain.layer_passes[0]);
        assert_eq!(a.identity.region_seed, seed01("tl"));
        assert_eq!(a.identity.region_seed, b.identity.region_seed);
        assert_eq!(a.identity.bbox_uv, b.identity.bbox_uv);
        assert_eq!(a.image.unwrap().1, b.image.unwrap().1);
        std::fs::remove_dir_all(dir).ok();
    }

    /// The point of `merge`: a region-placed clip spans the union. With a group
    /// box equal to the canvas, the merged composite must be bit-identical to
    /// the same masks showing that clip placed on the whole canvas — and not
    /// the per-region placement, where the clip restarts in each member.
    #[test]
    fn a_merged_clip_shows_one_image_across_the_union() {
        let (dir, pack) = merge_fixture("clip");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = FrameContext {
            elapsed_sec: 0.0,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let mut composite = |select: serde_json::Value, placement: &str| {
            let scene = clip_layer(select, placement);
            let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
            assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
            plan.tick(&gpu, &ctx, &overrides, true);
            render_composite(&gpu, &plan)
        };
        let merged = composite(serde_json::json!({ "group": "whole", "merge": true }), "region");
        let on_canvas = composite(serde_json::json!({ "group": "whole" }), "canvas");
        let per_region = composite(serde_json::json!({ "group": "whole" }), "region");
        std::fs::remove_dir_all(&dir).ok();
        assert!(merged.iter().any(|&b| b != 0), "the clip lit nothing");
        assert!(merged == on_canvas, "a merged clip must be one image across the union");
        assert!(merged != per_region, "not vacuous: separate placement restarts the clip per region");
    }

    /// Two solid stills on one full-canvas region, and the render bench the
    /// clip-fade tests share.
    struct FadeBench {
        dir: PathBuf,
        gpu: GpuContext,
        pack: LoadedPack,
        registry: EffectRegistry,
        audio: Arc<AudioFeatures>,
        sliders: Arc<SliderBank>,
        overrides: Arc<ParamOverrides>,
    }

    impl FadeBench {
        fn new(name: &str) -> Option<Self> {
            let pack = test_pack();
            let gpu = pollster::block_on(GpuContext::new_offscreen(64, 32, None, &pack, false, false)).ok()?;
            let dir = std::env::temp_dir().join(format!("wzrd-fade-test-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 0, 0, 255])).save(dir.join("red.png")).unwrap();
            image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 255, 255])).save(dir.join("blue.png")).unwrap();
            image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 255, 0, 255])).save(dir.join("green.png")).unwrap();
            Some(Self {
                dir,
                gpu,
                pack,
                registry: EffectRegistry::new(None),
                audio: AudioFeatures::new(),
                sliders: SliderBank::new(),
                overrides: ParamOverrides::new(),
            })
        }

        fn scene(clip: Option<&str>) -> SceneFile {
            let image = clip.map_or(String::new(), |c| {
                format!(r#","params":{{"image":{{"clip":"{c}.png","placement":"canvas","fit":"stretch"}}}}"#)
            });
            SceneFile::parse(&format!(
                r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},"effect":"videoClip"{image}}}]}}"#
            ))
            .unwrap()
        }

        /// The plan replacing `prev` once `clip` is clicked.
        fn click(&mut self, prev: Option<&mut PassPlan>, clip: Option<&str>, spec: ClipFadeSpec) -> PassPlan {
            self.apply(prev, &Self::scene(clip), spec)
        }

        fn apply(&mut self, prev: Option<&mut PassPlan>, scene: &SceneFile, spec: ClipFadeSpec) -> PassPlan {
            let carry = prev.as_deref().map_or(Carry::Fresh, Carry::Replace);
            let mut plan = PassPlan::build(&mut self.gpu, &self.pack, scene, &self.registry, &self.dir, carry).unwrap();
            if let Some(prev) = prev {
                plan.begin_clip_fades(&mut self.gpu, &self.pack, &self.registry, &self.dir, prev, spec);
            }
            plan
        }

        fn tick(&self, plan: &mut PassPlan) {
            let ctx = FrameContext {
                elapsed_sec: 0.0,
                bpm: 120.0,
                beat_offset: 0.0,
                audio: &self.audio,
                sliders: &self.sliders,
                audio_listen: 1.0,
            };
            plan.tick(&self.gpu, &ctx, &self.overrides, true);
        }

        /// Tick with all of the plan's fades at `mix`, render, and read (red, green,
        /// blue) at the left and right ends of the canvas.
        fn at_mix(&self, plan: &mut PassPlan, mix: f32) -> ([f32; 3], [f32; 3]) {
            let ago = |seconds: f32| Some(Instant::now() - std::time::Duration::from_secs_f32(mix * seconds));
            assert!(!plan.fades.is_empty() || !plan.retiring.is_empty(), "a fade in flight");
            for fade in plan.fades.iter_mut().flatten() {
                fade.started = ago(fade.seconds);
            }
            for r in &mut plan.retiring {
                r.started = ago(r.seconds);
            }
            self.tick(plan);
            let bytes = render_composite(&self.gpu, plan);
            (rgb_at(&bytes, 2), rgb_at(&bytes, 61))
        }
    }

    impl Drop for FadeBench {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.dir).ok();
        }
    }

    /// Red, green, blue of the Rgba16Float composite at column `x` (row 16).
    fn rgb_at(bytes: &[u8], x: usize) -> [f32; 3] {
        let at = (16 * 64 + x) * 8;
        let lane = |i: usize| {
            let bits = u16::from_le_bytes([bytes[at + i * 2], bytes[at + i * 2 + 1]]);
            let (exponent, fraction) = (((bits >> 10) & 0x1f) as i32, (bits & 0x3ff) as f32 / 1024.0);
            // The composite holds no negatives or infinities; denormals read as 0 here.
            if exponent == 0 { 0.0 } else { (1.0 + fraction) * 2f32.powi(exponent - 15) }
        };
        [lane(0), lane(1), lane(2)]
    }

    fn assert_rgb(got: [f32; 3], want: [f32; 3], what: &str) {
        let close = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.02);
        assert!(close, "{what}: got {got:?}, want {want:?}");
    }

    const LONG_FADE: f32 = 1000.0;
    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

    /// Every mode is exactly the old clip at its start and the new one at its
    /// end, and does its own thing in between.
    #[test]
    fn every_clip_fade_mode_goes_from_the_old_clip_to_the_new() {
        let Some(mut bench) = FadeBench::new("modes") else {
            eprintln!("no adapter — skipping");
            return;
        };
        for mode in 0..crate::drivers::ClipFade::MODES {
            let spec = ClipFadeSpec { seconds: LONG_FADE, mode };
            let mut a = bench.click(None, Some("red"), spec);
            bench.tick(&mut a);
            let mut b = bench.click(Some(&mut a), Some("blue"), spec);
            let what = format!("mode {mode}");

            let (left, right) = bench.at_mix(&mut b, 0.0);
            assert_rgb(left, RED, &what);
            assert_rgb(right, RED, &what);

            let (left, right) = bench.at_mix(&mut b, 0.5);
            let (want_left, want_right) = match mode {
                0 => ([0.5, 0.0, 0.5], [0.5, 0.0, 0.5]), // alpha
                1 => ([1.0, 0.0, 1.0], [1.0, 0.0, 1.0]), // add: both at full light
                // Luma: red (luma .46) is partly gone, darker blue (.27) not in yet.
                2 => ([0.34, 0.0, 0.0], [0.34, 0.0, 0.0]),
                3 => ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), // black: the dip's floor
                _ => unreachable!(),
            };
            assert_rgb(left, want_left, &what);
            assert_rgb(right, want_right, &what);
            if mode == 3 {
                // Out over the first 40%, black through the middle 20%, in over the last 40%.
                assert_rgb(bench.at_mix(&mut b, 0.2).0, [0.5, 0.0, 0.0], &what);
                assert_rgb(bench.at_mix(&mut b, 0.42).0, [0.0, 0.0, 0.0], &what);
                assert_rgb(bench.at_mix(&mut b, 0.58).0, [0.0, 0.0, 0.0], &what);
                assert_rgb(bench.at_mix(&mut b, 0.8).0, [0.0, 0.0, 0.5], &what);
            }

            let (left, right) = bench.at_mix(&mut b, 0.9999);
            assert_rgb(left, BLUE, &what);
            assert_rgb(right, BLUE, &what);
        }
    }

    /// A finished fade leaves plain `incoming`: no pass fading, the outgoing
    /// stream released. A dial edit mid-fade changes nothing about it.
    #[test]
    fn a_clip_fade_survives_edits_then_retires() {
        let Some(mut bench) = FadeBench::new("life") else {
            eprintln!("no adapter — skipping");
            return;
        };
        let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
        let mut a = bench.click(None, Some("red"), spec);
        bench.tick(&mut a);
        assert!(a.fades.is_empty(), "boot doesn't fade");
        let red = Arc::clone(&a.images[0].source);

        let mut b = bench.click(Some(&mut a), Some("blue"), spec);
        drop(a);
        bench.tick(&mut b);
        let started = b.fades[0].as_ref().unwrap().started;
        assert!(started.is_some(), "a still is current at once");

        // The same clip again (any other edit): the running fade goes on.
        let mut c = bench.click(Some(&mut b), Some("blue"), spec);
        drop(b);
        assert_eq!(c.fades[0].as_ref().unwrap().started, started);
        assert_rgb(bench.at_mix(&mut c, 0.5).0, [0.5, 0.0, 0.5], "after an edit");

        let fade = c.fades[0].as_mut().unwrap();
        fade.started = Some(Instant::now() - std::time::Duration::from_secs_f32(LONG_FADE));
        bench.tick(&mut c);
        assert!(c.fades.is_empty());
        assert!(c.layer_passes[0].fade.is_none());
        assert_eq!(Arc::strong_count(&red), 1, "the outgoing stream is released");
        assert_rgb(rgb_at(&render_composite(&bench.gpu, &c), 2), BLUE, "after the fade");

        // Fade time 0 is a cut.
        let cut = ClipFadeSpec { seconds: 0.0, mode: 0 };
        let d = bench.click(Some(&mut c), Some("red"), cut);
        assert!(d.fades.is_empty());
    }

    /// Two images at most: a third click keeps whichever of the two shows more.
    #[test]
    fn a_click_mid_fade_keeps_the_clip_that_shows_more() {
        let Some(mut bench) = FadeBench::new("third") else {
            eprintln!("no adapter — skipping");
            return;
        };
        let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
        let mut a = bench.click(None, Some("red"), spec);
        bench.tick(&mut a);
        let outgoing_of = |plan: &PassPlan| {
            let path = &plan.fades[0].as_ref().unwrap().outgoing.as_ref().unwrap().path;
            path.file_stem().unwrap().to_str().unwrap().to_string()
        };

        let mut early = bench.click(Some(&mut a), Some("blue"), spec);
        bench.at_mix(&mut early, 0.2);
        assert_eq!(outgoing_of(&bench.click(Some(&mut early), Some("green"), spec)), "red");
        // Back to the clip it was leaving: that one can't fade from itself.
        assert_eq!(outgoing_of(&bench.click(Some(&mut early), Some("red"), spec)), "blue");

        let mut late = bench.click(Some(&mut a), Some("blue"), spec);
        bench.at_mix(&mut late, 0.8);
        assert_eq!(outgoing_of(&bench.click(Some(&mut late), Some("green"), spec)), "blue");
    }

    /// A layer gaining or losing its image fades from or to nothing.
    #[test]
    fn a_layer_fades_from_and_to_no_image() {
        let Some(mut bench) = FadeBench::new("none") else {
            eprintln!("no adapter — skipping");
            return;
        };
        let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
        let mut empty = bench.click(None, None, spec);
        bench.tick(&mut empty);

        let mut fade_in = bench.click(Some(&mut empty), Some("red"), spec);
        assert_rgb(bench.at_mix(&mut fade_in, 0.5).0, [0.5, 0.0, 0.0], "fade in");

        let mut fade_out = bench.click(Some(&mut fade_in), None, spec);
        // Mid fade-in the clip shows as much as the nothing: it plays out.
        assert_rgb(bench.at_mix(&mut fade_out, 0.5).0, [0.5, 0.0, 0.0], "fade out");
    }

    /// A shader clip is its own layer that enters or leaves the scene, and it
    /// fades exactly as a clip does, in every mode and in both directions.
    #[test]
    fn a_shader_clip_crossfades_with_a_clip_in_every_mode() {
        let Some(mut bench) = FadeBench::new("shader") else {
            eprintln!("no adapter — skipping");
            return;
        };
        let scene = |json: &str| SceneFile::parse(&format!(r#"{{"version":1,"pack":"pack","layers":[{json}]}}"#)).unwrap();
        let clip = r#"{"id":"c","select":{"region":"a"},"effect":"videoClip","params":{"image":{"clip":"red.png","placement":"canvas","fit":"stretch"}}}"#;
        let bare = r#"{"id":"c","select":{"region":"a"},"effect":"videoClip"}"#;
        let shader = |colour: &str| {
            format!(r##"{{"id":"gen_x","select":{{"region":"a"}},"effect":"tint","params":{{"color":"{colour}"}}}}"##)
        };
        for mode in 0..crate::drivers::ClipFade::MODES {
            let spec = ClipFadeSpec { seconds: LONG_FADE, mode };
            let want_mid = match mode {
                0 => [0.5, 0.0, 0.5],
                1 => [1.0, 0.0, 1.0],
                3 => [0.0, 0.0, 0.0],
                _ => [0.34, 0.0, 0.0], // luma, as in the clip-to-clip test
            };
            // Clip on a plain layer → shader clip: the clip's layer goes.
            let mut from = bench.apply(None, &scene(clip), spec);
            bench.tick(&mut from);
            let mut to = bench.apply(Some(&mut from), &scene(&shader("#0000ff")), spec);
            assert_eq!(to.retiring.len(), 1);
            assert_rgb(bench.at_mix(&mut to, 0.0).0, RED, "clip → shader, start");
            assert_rgb(bench.at_mix(&mut to, 0.5).0, want_mid, "clip → shader, middle");
            assert_rgb(bench.at_mix(&mut to, 0.9999).0, BLUE, "clip → shader, end");

            // Clip on an author's layer → shader clip: the layer stays, loses its image.
            let mut from = bench.apply(None, &scene(clip), spec);
            bench.tick(&mut from);
            let both = format!("{bare},{}", shader("#0000ff"));
            let mut to = bench.apply(Some(&mut from), &scene(&both), spec);
            assert_rgb(bench.at_mix(&mut to, 0.5).0, want_mid, "image out, shader in");

            // Shader clip → clip: the shader's layer goes, the clip's arrives.
            let red_shader = shader("#ff0000");
            let mut from = bench.apply(None, &scene(&red_shader), spec);
            bench.tick(&mut from);
            let blue = clip.replace("red.png", "blue.png");
            let mut to = bench.apply(Some(&mut from), &scene(&blue), spec);
            assert_rgb(bench.at_mix(&mut to, 0.5).0, want_mid, "shader → clip, middle");
        }

        // Done: nothing retiring, nothing fading, the wall is the new layer alone.
        let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
        let mut from = bench.apply(None, &scene(clip), spec);
        bench.tick(&mut from);
        let mut to = bench.apply(Some(&mut from), &scene(&shader("#0000ff")), spec);
        // An edit mid-fade: the layer on its way out keeps going.
        let mut edited = bench.apply(Some(&mut to), &scene(&shader("#0000ff")), spec);
        assert_eq!(edited.retiring.len(), 1, "an edit doesn't cut what's leaving");
        assert_rgb(bench.at_mix(&mut edited, 0.5).0, [0.5, 0.0, 0.5], "after an edit");
        bench.at_mix(&mut edited, 1.0);
        assert!(edited.retiring.is_empty() && edited.fades.is_empty());
        assert_rgb(rgb_at(&render_composite(&bench.gpu, &edited), 2), BLUE, "after the fade");

        // Time 0 is a cut, both ways.
        let cut = ClipFadeSpec { seconds: 0.0, mode: 0 };
        let to = bench.apply(Some(&mut edited), &scene(clip), cut);
        assert!(to.retiring.is_empty() && to.fades.is_empty());
    }

    /// The outgoing clip keeps playing through the fade, its decoder fed and
    /// its uploads recycled along with the incoming one's.
    #[test]
    fn a_fade_keeps_the_outgoing_clip_playing() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let pack = test_pack();
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = |t: f32| FrameContext {
            elapsed_sec: t,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let dir = Path::new("/");
        let frame = |gpu: &GpuContext, plan: &mut PassPlan, t: f32| {
            plan.tick(gpu, &ctx(t), &overrides, true);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            plan.encode_uploads(gpu, &mut enc);
            plan.encode_composite(gpu, &mut enc, &gpu.composite_view, None);
            gpu.queue.submit(Some(enc.finish()));
            plan.after_submit();
            let _ = gpu.device.poll(wgpu::PollType::Poll);
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        let mut a = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
        frame(&gpu, &mut a, 0.0);
        let b_scene = clip_scene("hap_q.mov", 1.0);
        let mut b = PassPlan::build(&mut gpu, &pack, &b_scene, &registry, dir, Carry::Replace(&a)).unwrap();
        b.begin_clip_fades(&mut gpu, &pack, &registry, dir, &mut a, ClipFadeSpec { seconds: LONG_FADE, mode: 0 });
        drop(a);

        let t = 0.5;
        let mut outgoing_current = false;
        for _ in 0..400 {
            frame(&gpu, &mut b, t);
            let fade = b.fades[0].as_ref().unwrap();
            let out = fade.outgoing.as_ref().unwrap();
            outgoing_current = out.source().is_current(out.playhead(t as f64), 0.0, out.window);
            if outgoing_current && fade.started.is_some() {
                break;
            }
        }
        assert!(outgoing_current, "the outgoing clip reached the playhead");
        assert!(b.fades[0].as_ref().unwrap().started.is_some(), "the incoming clip landed, so the fade began");
    }

    /// An edge fade from boot through live edits: `identity.json` at load, then
    /// a group fade on plans already built (which grows the atlas), then back
    /// to hard edges. Two touching regions with a 1 px crack between them.
    #[test]
    fn edge_fades_reach_running_plans() {
        let dir = std::env::temp_dir().join(format!("wzrd-fade-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let half = |file: &str, x: std::ops::Range<u32>| {
            image::GrayImage::from_fn(128, 128, |px, _| image::Luma([if x.contains(&px) { 255 } else { 0 }]))
                .save(dir.join(file))
                .unwrap();
        };
        half("l.png", 0..63);
        half("r.png", 64..128);
        image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 255, 255, 255])).save(dir.join("white.png")).unwrap();
        std::fs::write(
            dir.join("pack.json"),
            serde_json::json!({
                "version": 1, "projector_resolution": [128, 128],
                "regions": [{ "id": "l", "mask": "l.png" }, { "id": "r", "mask": "r.png" }],
                "groups": [{ "id": "both", "members": ["l", "r"] }]
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(dir.join("identity.json"), r#"{"version":1,"feather":{"l":16}}"#).unwrap();
        let mut pack = LoadedPack::load(&dir).unwrap();
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = FrameContext {
            elapsed_sec: 0.0,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let scene = |select: serde_json::Value| {
            SceneFile::parse(
                &serde_json::json!({
                    "version": 1, "pack": "pack",
                    "layers": [{ "id": "b", "select": select, "effect": "videoClip",
                        "params": { "image": { "clip": "white.png", "placement": "canvas" } } }]
                })
                .to_string(),
            )
            .unwrap()
        };
        let mut build = |gpu: &mut GpuContext, pack: &LoadedPack, select| {
            PassPlan::build(gpu, pack, &scene(select), &registry, &dir, Carry::Fresh).unwrap()
        };
        let mut on_region = build(&mut gpu, &pack, serde_json::json!({ "region": "l" }));
        let mut on_group = build(&mut gpu, &pack, serde_json::json!({ "group": "both", "merge": true }));
        // Red channel at mid height (the composite is RGBA16F).
        let row = |gpu: &GpuContext, plan: &mut PassPlan| {
            plan.tick(gpu, &ctx, &overrides, true);
            let bytes = render_composite(gpu, plan);
            move |x: usize| {
                let at = (64 * 128 + x) * 8;
                let bits = u16::from_le_bytes([bytes[at], bytes[at + 1]]) as i32;
                if bits == 0 {
                    return 0.0f32;
                }
                (1.0 + (bits & 1023) as f32 / 1024.0) * 2f32.powi((bits >> 10) - 15)
            }
        };

        // Boot: a region's fade is in the atlas, and a group at 0 uses it.
        let r = row(&gpu, &mut on_region);
        let full = r(32);
        assert!(full > 0.0, "the clip lit nothing");
        assert!(r(62) < full / 2.0 && r(0) < full / 2.0, "faded at its edge and at the canvas border");
        assert_eq!(r(80), 0.0, "and only inside its own mask");
        let g = row(&gpu, &mut on_group);
        assert!(g(62) < full / 2.0, "a group at 0: members keep their own fades");
        assert_eq!(g(127), full, "a member with none stays hard");

        // A group fade lands on running plans; the atlas grows for it.
        let group_fade = |px| Some([("both".to_string(), px)].into_iter().collect());
        pack.apply_edge_fade_delta(None, group_fade(Some(0.125))).unwrap();
        let bake = |pack: &LoadedPack| {
            let layout = pack.feather_layout();
            let changes = layout.changes(&pack.feather_baked, pack.region_count);
            crate::feather::spawn_bake(layout, changes, pack.mask_paths(), 128, 128).recv().unwrap()
        };
        let baked = bake(&pack);
        assert!(crate::gpu::land_feather(&mut gpu, &mut pack, baked), "two more slices");
        on_region.feather_landed(&gpu, &pack, true);
        on_group.feather_landed(&gpu, &pack, true);
        let g = row(&gpu, &mut on_group);
        assert_eq!((g(62), g(64)), (full, full), "the seam is inside the group's outline: lit");
        assert!(g(1) < full / 2.0 && g(126) < full / 2.0, "the outline fades");
        assert!(row(&gpu, &mut on_region)(62) < full / 2.0, "the region alone keeps its own fade");

        // Back to hard edges: raw masks return, no growth.
        pack.apply_edge_fade_delta(Some([("l".to_string(), None)].into_iter().collect()), group_fade(Some(0.0))).unwrap();
        let baked = bake(&pack);
        assert!(!crate::gpu::land_feather(&mut gpu, &mut pack, baked));
        on_region.feather_landed(&gpu, &pack, false);
        on_group.feather_landed(&gpu, &pack, false);
        let (r, g) = (row(&gpu, &mut on_region), row(&gpu, &mut on_group));
        assert_eq!((r(0), r(62)), (full, full), "the raw mask is back");
        assert_eq!((g(0), g(127)), (full, full));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `canvas`: the whole frame, unmasked and unscissored, where a region's
    /// layer lights only its mask. One region on the left half of the frame.
    #[test]
    fn a_canvas_layer_lights_the_whole_frame() {
        let dir = std::env::temp_dir().join(format!("wzrd-canvas-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::GrayImage::from_fn(128, 128, |px, _| image::Luma([if px < 64 { 255 } else { 0 }]))
            .save(dir.join("l.png"))
            .unwrap();
        image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 255, 255, 255])).save(dir.join("white.png")).unwrap();
        std::fs::write(
            dir.join("pack.json"),
            serde_json::json!({ "version": 1, "projector_resolution": [128, 128], "regions": [{ "id": "l", "mask": "l.png" }] })
                .to_string(),
        )
        .unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = FrameContext {
            elapsed_sec: 0.0,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };
        let mut lit = |select: serde_json::Value| {
            let scene = SceneFile::parse(
                &serde_json::json!({
                    "version": 1, "pack": "pack",
                    "layers": [{ "id": "b", "select": select, "effect": "videoClip",
                        "params": { "image": { "clip": "white.png", "placement": "region", "fit": "fill" } } }]
                })
                .to_string(),
            )
            .unwrap();
            let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
            plan.tick(&gpu, &ctx, &overrides, true);
            let bytes = render_composite(&gpu, &mut plan);
            // Red channel (RGBA16F) at a few points on the middle row.
            [2usize, 60, 70, 125].map(|x| u16::from_le_bytes([bytes[(64 * 128 + x) * 8], bytes[(64 * 128 + x) * 8 + 1]]) != 0)
        };
        assert_eq!(lit(serde_json::json!({ "region": "l" })), [true, true, false, false], "a region lights its mask only");
        assert_eq!(lit(serde_json::json!({ "canvas": true })), [true, true, true, true], "canvas lights every pixel");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn region_scissor_pads_for_the_filter_and_clamps() {
        // Same-size atlas: support texels [10, 20) x [4, 8) → ±2 px.
        let s = region_scissor([10.0 / 64.0, 4.0 / 32.0, 20.0 / 64.0, 8.0 / 32.0], (64, 32), (64, 32));
        assert_eq!(s, [8, 2, 14, 8]);
        // Touching the canvas edge clamps instead of going negative / past.
        assert_eq!(region_scissor([0.0, 0.0, 1.0, 1.0], (64, 32), (64, 32)), [0, 0, 64, 32]);
        // Empty support → zero-area rect (the pass is skipped).
        assert_eq!(region_scissor([0.0; 4], (64, 32), (64, 32)), [0, 0, 0, 0]);
        // A 2x-upscaled composite pads by one *mask* texel = 2 px, plus 1.
        let s = region_scissor([0.5, 0.5, 0.75, 0.75], (64, 32), (128, 64));
        assert_eq!(s, [61, 29, 38, 22]);
    }

    #[test]
    fn layer_opacity_folds_mute_and_solo() {
        let o = crate::drivers::ParamOverrides::new();
        assert_eq!(layer_opacity(&o, "a", false), 1.0);
        o.set("a", LAYER_OPACITY, 0.4);
        assert!((layer_opacity(&o, "a", false) - 0.4).abs() < 1e-6);
        o.set("a", LAYER_OPACITY, 3.0);
        assert_eq!(layer_opacity(&o, "a", false), 1.0);
        o.set("a", LAYER_MUTE, 1.0);
        assert_eq!(layer_opacity(&o, "a", false), 0.0);
        o.clear("a", LAYER_MUTE);
        // Another layer soloed silences this one; soloing it restores it.
        assert_eq!(layer_opacity(&o, "a", true), 0.0);
        o.set("a", LAYER_SOLO, 1.0);
        assert_eq!(layer_opacity(&o, "a", true), 1.0);
    }

    /// D1: an integrated dial starts at the closed form (value × clock), then follows
    /// ∫ value · d(clock) through a ride, an operator pin and a rebuild, while
    /// `f_param` keeps reading the dial.
    #[test]
    fn integrated_dial_rides_smoothly_and_carries() {
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(64, 32, None, &test_pack(), false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let pack = test_pack();
        let registry = EffectRegistry::new(None);
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = |t: f32| FrameContext { elapsed_sec: t, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
        let scene = SceneFile::parse(
            &serde_json::json!({
                "version": 1, "pack": "pack",
                "layers": [{ "id": "w", "select": { "region": "a" }, "params": { "speed": 2.0 }, "effect": {
                    "inline": true,
                    "wgsl": "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(fract(i_param(1u)) * mask); }",
                    "inputs": [
                        { "name": "gain", "type": "float", "default": 1.0 },
                        { "name": "speed", "type": "float", "default": 1.0, "integrate": true }
                    ] } }]
            })
            .to_string(),
        )
        .unwrap();
        let read = |plan: &PassPlan| -> (f32, f32) {
            let at = plan.layer_passes[0].slot * plan.uniform_stride;
            let p: LayerParamsGpu =
                bytemuck::pod_read_unaligned(&plan.uniform_bytes[at..at + std::mem::size_of::<LayerParamsGpu>()]);
            (p.params_f[0][1], p.params_i[0][1])
        };
        let mut a = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Fresh).unwrap();
        a.tick(&gpu, &ctx(1.0), &overrides, true);
        assert_eq!(read(&a), (2.0, 2.0), "first tick: the closed form, speed × time");
        // The operator rides speed to 4: the phase bends, it doesn't jump to 4 × 1.5.
        overrides.set("w", "speed", 4.0);
        a.tick(&gpu, &ctx(1.5), &overrides, true);
        assert_eq!(read(&a), (4.0, 4.0)); // 2 + 4 × 0.5
        // Integrates on frames that don't upload too.
        a.tick(&gpu, &ctx(1.75), &overrides, false);
        // A rebuild (same leg) carries the integral; so does the other leg's mirror.
        let mut b = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Replace(&a)).unwrap();
        b.tick(&gpu, &ctx(2.0), &overrides, true);
        assert_eq!(read(&b), (4.0, 6.0)); // 4 + 4 × 0.5
        let mut c = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Mirror(&b)).unwrap();
        c.tick(&gpu, &ctx(2.0), &overrides, true);
        assert_eq!(read(&c).1, 6.0);
    }

    /// D1 bars clock: a tempo change mid-ride leaves the integral continuous (the
    /// transport holds the beat position), and `wrap` folds it.
    #[test]
    fn bars_integral_survives_a_bpm_change() {
        let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
        let bars = Integrate { clock: IntegrateClock::Bars, wrap: Some(1.0) };
        let mut it = Integrator::new("l", "speed", bars, None);
        let mut tr = crate::drivers::Transport::new(120.0);
        tr.seek(2.0); // 1 bar in at 120 bpm
        it.step(3.0, it.clock(&tr.frame_context(&audio, &sliders, 1.0)));
        assert!((it.acc - 3.0).abs() < 1e-5);
        tr.set_bpm(60.0);
        it.step(3.0, it.clock(&tr.frame_context(&audio, &sliders, 1.0)));
        assert!((it.acc - 3.0).abs() < 1e-5, "a bpm change alone moves nothing: {}", it.acc);
        assert!(it.shader_value().abs() < 1e-5, "wrap 1 folds 3 bars to 0");
    }

    #[test]
    fn layer_wall_defaults_off_and_clamps() {
        let o = crate::drivers::ParamOverrides::new();
        assert_eq!(layer_wall(&o, "a"), 0.0);
        o.set("a", LAYER_WALL, 0.25);
        assert!((layer_wall(&o, "a") - 0.25).abs() < 1e-6);
        o.set("a", LAYER_WALL, 4.0);
        assert_eq!(layer_wall(&o, "a"), 1.0);
        o.set("a", LAYER_WALL, -1.0);
        assert_eq!(layer_wall(&o, "a"), 0.0);
    }


    // ---------- shader-memory Phase 3 (M1) ----------

    /// An inline memory effect: `update` and `effect` bodies, a stable `name` (K9's
    /// effect identity) and optionally a dial / an image input.
    fn memory_fx(name: &str, update: &str, effect: &str, inputs: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "inline": true,
            "name": name,
            "wgsl": format!(
                "fn update(uv: vec2<f32>) -> vec4<f32> {{ {update} }}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {effect} }}"
            ),
            "inputs": inputs,
        })
    }

    /// Adds `dt` to red each update, writes the age it read into green.
    const ACC_UPDATE: &str = "let m = sample_feedback(uv); return vec4<f32>(m.r + state.dt, f32(feedback_age()), 0.0, 0.0);";
    const ACC_EFFECT: &str = "return vec4<f32>(sample_feedback(uv).r, 0.0, 0.0, 0.0) * mask;";

    fn memory_scene(layers: serde_json::Value) -> SceneFile {
        SceneFile::parse(&serde_json::json!({ "version": 1, "pack": "pack", "layers": layers }).to_string()).unwrap()
    }

    /// Ticks `plan` at transport time `frame / 60` for each frame in `frames`, rendering
    /// each (stages + updates + composite), as a leg does.
    fn run_frames(gpu: &GpuContext, plan: &mut PassPlan, overrides: &ParamOverrides, frames: std::ops::Range<u32>) {
        let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
        for k in frames {
            let ctx = FrameContext { elapsed_sec: k as f32 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
            plan.tick(gpu, &ctx, overrides, true);
            render_composite(gpu, plan);
        }
    }

    /// The memory's (min, max) of one channel over the whole texture.
    fn channel_range(gpu: &GpuContext, plan: &PassPlan, layer: &str, c: usize) -> (f32, f32) {
        let (_, _, texels) = plan.memory_texels(gpu, layer).expect("a memory");
        texels.iter().fold((f32::MAX, f32::MIN), |(lo, hi), t| (lo.min(t[c]), hi.max(t[c])))
    }

    /// K1/K2/K8: an update accumulates frame over frame (reading last frame's memory),
    /// `effect()` draws this frame's, `feedback_age` counts updates, and at `dt` 0 no
    /// update runs: the memory is byte-identical a second of frames later.
    #[test]
    fn memory_persists_and_holds_still_when_paused() {
        let (dir, pack) = merge_fixture("memory-persist");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let fx = memory_fx("acc", ACC_UPDATE, ACC_EFFECT, serde_json::json!([]));
        let scene = memory_scene(serde_json::json!([{ "id": "m", "select": { "region": "br" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert_eq!(plan.memory_layers().collect::<Vec<_>>(), ["m"]);
        run_frames(&gpu, &mut plan, &overrides, 0..31); // frame 0: dt 0, then 30 updates
        let (lo, hi) = channel_range(&gpu, &plan, "m", 0);
        assert!((lo - 0.5).abs() < 2e-3 && (hi - 0.5).abs() < 2e-3, "30 × 1/60: {lo}..{hi}");
        assert_eq!(channel_range(&gpu, &plan, "m", 1), (29.0, 29.0), "the last update read age 29");
        // effect() reads this frame's memory: the composite shows the 30th update.
        let lit = composite_rgb(&render_composite(&gpu, &plan), 96, 96)[0];
        assert!((lit - 0.5).abs() < 2e-3, "{lit}");

        let before = plan.memory_texels(&gpu, "m").unwrap().2;
        for _ in 0..60 {
            run_frames(&gpu, &mut plan, &overrides, 30..31); // the clock holds: dt 0
        }
        assert_eq!(plan.memory_texels(&gpu, "m").unwrap().2, before, "paused memory is frozen");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K9: a rebuild keeping effect + box + canvas keeps the memory (a dial change, a
    /// clip change); a new effect id starts it at 0; so does the operator's Clear
    /// (`feedback_age` back to 0). `Carry::Mirror` (the other leg) never shares it.
    #[test]
    fn memory_survives_dials_and_clips_and_clears_on_effect_change() {
        let (dir, pack) = merge_fixture("memory-k9");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 255, 255, 255])).save(dir.join("white.png")).unwrap();
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let inputs = serde_json::json!([{ "name": "gain", "type": "float", "default": 1.0 }, { "name": "image", "type": "image" }]);
        let layer = |name: &str, gain: f32, clip: &str| {
            memory_scene(serde_json::json!([{
                "id": "m", "select": { "region": "br" },
                "effect": memory_fx(name, ACC_UPDATE, ACC_EFFECT, inputs.clone()),
                "params": { "gain": gain, "image": { "clip": clip } }
            }]))
        };
        let mut plan = PassPlan::build(&mut gpu, &pack, &layer("acc", 1.0, "gradient.png"), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..31);
        assert!((channel_range(&gpu, &plan, "m", 0).1 - 0.5).abs() < 2e-3);

        for (what, scene) in [("a dial", layer("acc", 0.3, "gradient.png")), ("a clip", layer("acc", 0.3, "white.png"))] {
            let next = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Replace(&plan)).unwrap();
            plan = next;
            assert!((channel_range(&gpu, &plan, "m", 0).1 - 0.5).abs() < 2e-3, "{what} change keeps the memory");
        }
        run_frames(&gpu, &mut plan, &overrides, 31..37);
        assert!((channel_range(&gpu, &plan, "m", 0).1 - 0.6).abs() < 2e-3, "and it carries on: {}", channel_range(&gpu, &plan, "m", 0).1);

        let mirrored = PassPlan::build(&mut gpu, &pack, &layer("acc", 0.3, "white.png"), &registry, &dir, Carry::Mirror(&plan)).unwrap();
        assert!(mirrored.memory_texels(&gpu, "m").is_none(), "the other leg never shares a memory");

        assert!(plan.clear_memory("m") && !plan.clear_memory("nope"));
        run_frames(&gpu, &mut plan, &overrides, 37..38);
        assert!((channel_range(&gpu, &plan, "m", 0).1 - 1.0 / 60.0).abs() < 1e-3, "Clear: regrows from 0, {}", channel_range(&gpu, &plan, "m", 0).1);
        assert_eq!(channel_range(&gpu, &plan, "m", 1), (0.0, 0.0), "feedback_age restarts");

        let renamed = PassPlan::build(&mut gpu, &pack, &layer("other", 0.3, "white.png"), &registry, &dir, Carry::Replace(&plan)).unwrap();
        plan = renamed;
        run_frames(&gpu, &mut plan, &overrides, 38..39);
        assert!((channel_range(&gpu, &plan, "m", 0).1 - 1.0 / 60.0).abs() < 1e-3, "a new effect id starts at 0: {}", channel_range(&gpu, &plan, "m", 0).1);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K6/K10: operator dials never reach memory and a layer that doesn't draw runs no
    /// update: opacity 0 → 1 and a mute leave the memory where it was.
    #[test]
    fn faders_and_mute_leave_memory_waiting() {
        let (dir, pack) = merge_fixture("memory-fader");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let fx = memory_fx("acc", ACC_UPDATE, ACC_EFFECT, serde_json::json!([]));
        let scene = memory_scene(serde_json::json!([{ "id": "m", "select": { "region": "br" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..13);
        overrides.set("m", LAYER_OPACITY, 0.0);
        run_frames(&gpu, &mut plan, &overrides, 13..40);
        overrides.set("m", LAYER_OPACITY, 1.0);
        overrides.set("m", LAYER_MUTE, 1.0);
        run_frames(&gpu, &mut plan, &overrides, 40..70);
        let held = channel_range(&gpu, &plan, "m", 0).1;
        assert!((held - 0.2).abs() < 2e-3, "12 updates only: {held}");
        overrides.clear("m", LAYER_MUTE);
        run_frames(&gpu, &mut plan, &overrides, 70..76);
        let held = channel_range(&gpu, &plan, "m", 0).1;
        assert!((held - 0.3).abs() < 2e-3, "resumes where it waited: {held}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K6: an update returning NaN or Inf leaves 0 (and the clamp under `--still`'s
    /// diagnosis, where it reads as "blew up"); a runaway value stops at ±65 000.
    #[test]
    fn a_nan_update_leaves_zero() {
        let (dir, pack) = merge_fixture("memory-nan");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let bad = "let z = state.dt * 0.0; return vec4<f32>(z / z, 1.0 / z, -1.0 / z, 1.0e30 * (state.dt + 1.0));";
        let fx = memory_fx("nan", bad, ACC_EFFECT, serde_json::json!([]));
        let scene = memory_scene(serde_json::json!([{ "id": "m", "select": { "region": "br" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..3);
        for (c, want) in [(0, 0.0), (1, 0.0), (2, 0.0), (3, 65000.0)] {
            let got = channel_range(&gpu, &plan, "m", c);
            assert!((got.0 - want).abs() <= 32.0 && (got.1 - want).abs() <= 32.0, "channel {c}: {got:?}");
        }
        plan.diagnose_memory = true;
        run_frames(&gpu, &mut plan, &overrides, 3..4);
        assert!(channel_range(&gpu, &plan, "m", 0).0 > 60000.0, "diagnosing: a NaN marks the clamp");
        std::fs::remove_dir_all(&dir).ok();
    }

    // ---------- shader-memory Phase 4 (M3): steps + scale ----------

    /// A canvas-layer memory effect with a `"memory"` block (K13).
    fn shaped_fx(name: &str, update: &str, effect: &str, memory: serde_json::Value) -> serde_json::Value {
        let mut fx = memory_fx(name, update, effect, serde_json::json!([]));
        fx["memory"] = memory;
        fx
    }

    fn canvas_layer(fx: serde_json::Value) -> SceneFile {
        memory_scene(serde_json::json!([{ "id": "m", "select": { "canvas": true }, "effect": fx }]))
    }

    /// K13: `steps` updates run back to back, step n + 1 reading step n's picture (a
    /// +1 per update lands `steps` per frame, for odd and even step counts alike), and
    /// `feedback_age()` counts steps: the last update of frame f reads `steps·f − 1`,
    /// and `effect()` reads that too.
    #[test]
    fn steps_run_in_order_and_age_counts_them() {
        let (dir, pack) = merge_fixture("memory-steps");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let update = "let m = sample_feedback(uv); return vec4<f32>(m.r + 1.0, f32(feedback_age()), 0.0, 0.0);";
        let effect = "return vec4<f32>(sample_feedback(uv).r / 1000.0, f32(feedback_age()) / 1000.0, 0.0, 0.0);";
        for steps in [1u32, 2, 3, 4] {
            let fx = shaped_fx(&format!("steps{steps}"), update, effect, serde_json::json!({ "steps": steps, "scale": 0.5 }));
            let mut plan = PassPlan::build(&mut gpu, &pack, &canvas_layer(fx), &registry, &dir, Carry::Fresh).unwrap();
            run_frames(&gpu, &mut plan, &overrides, 0..10); // frame 0: dt 0, then 9 frames
            // The 10th by hand, keeping its composite (a second render of one tick would
            // run its steps again).
            let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
            let ctx = FrameContext { elapsed_sec: 10.0 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
            plan.tick(&gpu, &ctx, &overrides, true);
            let composite = render_composite(&gpu, &plan);
            let want = (10 * steps) as f32;
            assert_eq!(channel_range(&gpu, &plan, "m", 0), (want, want), "{steps} steps × 10 frames, each reading the last");
            assert_eq!(channel_range(&gpu, &plan, "m", 1), (want - 1.0, want - 1.0), "{steps} steps: the last update's age");
            let lit = composite_rgb(&composite, 64, 64);
            assert!((lit[0] - want / 1000.0).abs() < 1e-3 && (lit[1] - (want - 1.0) / 1000.0).abs() < 1e-3, "{steps}: effect() {lit:?}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K13: the scale code reaches `memory_meta.w` and `feedback_texel()`: on a
    /// 128-px canvas a ½-scale memory is 64 texels of 2 px, a ¼ one 32 of 4 px.
    #[test]
    fn scale_code_reaches_memory_meta_and_feedback_texel() {
        let (dir, pack) = merge_fixture("memory-scale");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let update = "let t = feedback_texel(); return vec4<f32>(t.x * 128.0, t.y * 128.0, f32(layer.memory_meta.w), 0.0);";
        for (scale, size, code) in [(1.0, 128u32, 0.0f32), (0.5, 64, 1.0), (0.25, 32, 2.0)] {
            let fx = shaped_fx("texel", update, ACC_EFFECT, serde_json::json!({ "scale": scale }));
            let mut plan = PassPlan::build(&mut gpu, &pack, &canvas_layer(fx), &registry, &dir, Carry::Fresh).unwrap();
            run_frames(&gpu, &mut plan, &overrides, 0..2);
            let (w, h, _) = plan.memory_texels(&gpu, "m").unwrap();
            assert_eq!((w, h), (size, size), "scale {scale}");
            let px = 1.0 / scale as f32;
            assert_eq!(channel_range(&gpu, &plan, "m", 0), (px, px), "feedback_texel().x at {scale}");
            assert_eq!(channel_range(&gpu, &plan, "m", 1), (px, px), "feedback_texel().y at {scale}");
            assert_eq!(channel_range(&gpu, &plan, "m", 2), (code, code), "memory_meta.w at {scale}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K13: `load_feedback` reads one texel exactly (no filtering), 0 out of range.
    /// Step 0 seeds each texel with its own index; step 1 reads it back and its right
    /// neighbour's (the last column's neighbour is out of range).
    #[test]
    fn load_feedback_is_exact() {
        let (dir, pack) = merge_fixture("memory-load");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let update = "let me = vec2<i32>(floor((uv - layer.layer_box.xy) / feedback_texel())); \
            if (feedback_age() == 0u) { return vec4<f32>(vec2<f32>(me), 0.0, 0.0); } \
            let own = load_feedback(me); let right = load_feedback(me + vec2<i32>(1, 0)); \
            return vec4<f32>(own.xy, right.x, select(0.0, 1.0, all(own.xy == vec2<f32>(me))));";
        let fx = shaped_fx("load", update, ACC_EFFECT, serde_json::json!({ "steps": 2, "scale": 0.5 }));
        let mut plan = PassPlan::build(&mut gpu, &pack, &canvas_layer(fx), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..2);
        let (w, h, texels) = plan.memory_texels(&gpu, "m").unwrap();
        assert_eq!((w, h), (64, 64));
        for y in 0..h as usize {
            for x in 0..w as usize {
                let t = texels[y * w as usize + x];
                let right = if x + 1 < w as usize { (x + 1) as f32 } else { 0.0 };
                assert_eq!(t, [x as f32, y as f32, right, 1.0], "texel ({x}, {y})");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K9 + K13: a rebuild keeping steps and scale keeps the memory; a change of
    /// either is a new memory shape and starts at 0.
    #[test]
    fn a_memory_shape_change_clears() {
        let (dir, pack) = merge_fixture("memory-shape");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let scene = |memory: serde_json::Value| canvas_layer(shaped_fx("acc", ACC_UPDATE, ACC_EFFECT, memory));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene(serde_json::json!({ "steps": 2, "scale": 0.5 })), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..16);
        let kept = channel_range(&gpu, &plan, "m", 0).1;
        assert!((kept - 0.5).abs() < 2e-3, "2 steps × 15 frames × 1/60: {kept}");
        plan = PassPlan::build(&mut gpu, &pack, &scene(serde_json::json!({ "steps": 2, "scale": 0.5 })), &registry, &dir, Carry::Replace(&plan)).unwrap();
        assert!((channel_range(&gpu, &plan, "m", 0).1 - kept).abs() < 1e-6, "same shape: kept");
        for (k, memory) in [serde_json::json!({ "steps": 3, "scale": 0.5 }), serde_json::json!({ "steps": 3, "scale": 0.25 })].into_iter().enumerate() {
            plan = PassPlan::build(&mut gpu, &pack, &scene(memory.clone()), &registry, &dir, Carry::Replace(&plan)).unwrap();
            assert!(plan.memory_texels(&gpu, "m").is_none(), "{memory}: a new shape starts over");
            let f = 16 + k as u32;
            run_frames(&gpu, &mut plan, &overrides, f..f + 1);
            let got = channel_range(&gpu, &plan, "m", 0).1;
            assert!((got - 3.0 / 60.0).abs() < 1e-3, "{memory}: regrows from 0, {got}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K4: one scissored update per region, each with its own `LayerParams`, so on a
    /// two-region layer the memory under each region holds that region's own clip
    /// placement (the gradient restarts in each box), and `sample_image` reads in
    /// `update` what `effect()` reads there.
    #[test]
    fn each_region_writes_its_own_clip_placement_into_memory() {
        let (dir, pack) = merge_fixture("memory-regions");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let fx = memory_fx(
            "copy",
            "return sample_image(uv);",
            "return sample_feedback(uv) * mask;",
            serde_json::json!([{ "name": "image", "type": "image" }]),
        );
        let scene = memory_scene(serde_json::json!([{
            "id": "m", "select": { "group": "whole" }, "effect": fx,
            "params": { "image": { "clip": "gradient.png", "placement": "region", "fit": "stretch" } }
        }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..2);
        let (w, _, texels) = plan.memory_texels(&gpu, "m").unwrap();
        assert_eq!(w, 128, "the union of both boxes");
        let at = |x: usize, y: usize| texels[y * w as usize + x];
        // Same place in each box, same colour; across one box the gradient moves.
        for (a, b) in [((8, 32), (72, 96)), ((40, 16), (104, 80))] {
            let (ta, tb) = (at(a.0, a.1), at(b.0, b.1));
            assert!((0..3).all(|c| (ta[c] - tb[c]).abs() < 0.02), "{a:?} {ta:?} vs {b:?} {tb:?}");
        }
        assert!((at(8, 32)[0] - at(40, 32)[0]).abs() > 0.1, "the gradient runs across tl's box");
        let composite = render_composite(&gpu, &plan);
        let (lit, mem) = (composite_rgb(&composite, 104, 80), at(104, 80));
        assert!((0..3).all(|c| (lit[c] - mem[c]).abs() < 0.01), "effect() drew the memory: {lit:?} {mem:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K10: a TAKE seeds the plan going live from live's memories when its ramp
    /// starts. A dial tweak keeps live's memory (the trails continue on the wall); a
    /// changed effect id, or a layer live never had, starts at 0 there.
    #[test]
    fn take_keeps_lives_memory_for_the_same_effect_and_starts_new_ones_at_zero() {
        let (dir, pack) = merge_fixture("memory-take");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, true, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let inputs = serde_json::json!([{ "name": "gain", "type": "float", "default": 1.0 }]);
        let layers = |name: &str, gain: f32, extra: bool| {
            let mut l = vec![serde_json::json!({
                "id": "m", "select": { "region": "br" },
                "effect": memory_fx(name, ACC_UPDATE, ACC_EFFECT, inputs.clone()), "params": { "gain": gain }
            })];
            if extra {
                l.push(serde_json::json!({ "id": "n", "select": { "region": "tl" }, "effect": memory_fx("acc", ACC_UPDATE, ACC_EFFECT, inputs.clone()) }));
            }
            memory_scene(serde_json::Value::Array(l))
        };
        let mut live = PassPlan::build(&mut gpu, &pack, &layers("acc", 1.0, false), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut live, &overrides, 0..31);

        // Design was edited a while ago and grew its own memories.
        let mut design = PassPlan::build(&mut gpu, &pack, &layers("acc", 0.5, true), &registry, &dir, Carry::Mirror(&live)).unwrap();
        run_frames(&gpu, &mut design, &overrides, 0..7);
        design.seed_memory_from(&gpu, &live);
        assert!((channel_range(&gpu, &design, "m", 0).1 - 0.5).abs() < 2e-3, "a dial tweak keeps live's: {}", channel_range(&gpu, &design, "m", 0).1);
        run_frames(&gpu, &mut design, &overrides, 7..8);
        assert!((channel_range(&gpu, &design, "n", 0).1 - 1.0 / 60.0).abs() < 1e-3, "a layer new to live starts at 0: {}", channel_range(&gpu, &design, "n", 0).1);
        assert!((channel_range(&gpu, &design, "m", 0).1 - (0.5 + 1.0 / 60.0)).abs() < 2e-3);

        let mut other = PassPlan::build(&mut gpu, &pack, &layers("swirl", 1.0, false), &registry, &dir, Carry::Mirror(&live)).unwrap();
        run_frames(&gpu, &mut other, &overrides, 0..10);
        other.seed_memory_from(&gpu, &live);
        run_frames(&gpu, &mut other, &overrides, 10..11);
        assert!((channel_range(&gpu, &other, "m", 0).1 - 1.0 / 60.0).abs() < 1e-3, "a changed effect id starts at 0: {}", channel_range(&gpu, &other, "m", 0).1);
        std::fs::remove_dir_all(&dir).ok();
    }

    // ---------- shader-memory Phase 4 (P1–P3) ----------

    /// An inline effect with a bake: `prepare` and `effect` bodies, a stable `name`.
    fn prepare_fx(name: &str, prepare: &str, effect: &str) -> serde_json::Value {
        serde_json::json!({
            "inline": true,
            "name": name,
            "wgsl": format!(
                "fn prepare(uv: vec2<f32>) -> vec4<f32> {{ {prepare} }}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {effect} }}"
            ),
        })
    }

    /// One engine frame of bakes: a tile (or the mips) of the oldest unfinished bake.
    fn bake_frame(gpu: &GpuContext) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        gpu.bakes.encode_step(gpu, &mut enc, &mut None);
        gpu.queue.submit(Some(enc.finish()));
        gpu.bakes.after_submit();
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    }

    fn bake_layer<'p>(plan: &'p PassPlan, layer: &str) -> &'p LayerBake {
        plan.bakes.iter().find(|b| b.layer_id == layer).expect("a bake")
    }

    const READ_BAKE: &str = "return sample_prepared(uv, 0.0) * mask;";

    /// P1/P2: the bake covers the layer's box at canvas uv (`sample_prepared` maps into
    /// it, 0 outside); a new layer draws nothing until its bake lands, and the bake
    /// takes several one-tile frames; the layer draws once its plan takes it.
    #[test]
    fn a_bake_lands_tile_by_tile_and_reads_at_canvas_uv() {
        let (dir, pack) = merge_fixture("prepare-land");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        // The bake is its own uv; effect() reads it here and half a canvas up-left (outside the box).
        let fx = prepare_fx(
            "uvbake",
            "return vec4<f32>(uv, 0.25, 1.0);",
            "return (sample_prepared(uv, 0.0) + vec4<f32>(0.0, 0.0, sample_prepared(uv - vec2<f32>(0.5), 0.0).b, 0.0)) * mask;",
        );
        let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..2);
        assert!(bake_layer(&plan, "p").shown.is_none());
        assert_eq!(composite_rgb(&render_composite(&gpu, &plan), 96, 96), [0.0; 3], "no bake, no light");
        let mut frames = 0;
        while !bake_layer(&plan, "p").want.is_done() {
            bake_frame(&gpu);
            frames += 1;
            assert!(frames < 100, "the bake finishes");
        }
        assert!(frames > 2, "a box of ~66×66 px takes several 1024 px tiles plus the mips: {frames}");
        run_frames(&gpu, &mut plan, &overrides, 2..3);
        let got = composite_rgb(&render_composite(&gpu, &plan), 96, 96);
        let want = [96.5 / 128.0, 96.5 / 128.0, 0.25];
        assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 4e-3), "the bake at canvas uv: {got:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// P2: a box wider than a tile bakes in spans of a row (the tile in a scratch
    /// texture's corner, copied to its column), and the spans land where whole rows
    /// would: each texel holds its own canvas uv.
    #[test]
    fn a_wide_box_bakes_in_row_spans_to_the_right_texels() {
        let (w, h) = (2048u32, 8u32);
        let dir = std::env::temp_dir().join(format!("wzrd-prepare-spans-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::GrayImage::from_pixel(w, h, image::Luma([255])).save(dir.join("all.png")).unwrap();
        let pack = serde_json::json!({ "version": 1, "projector_resolution": [w, h], "regions": [{ "id": "all", "mask": "all.png" }] });
        std::fs::write(dir.join("pack.json"), pack.to_string()).unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        // No GPU timing: every tile is the first size (1024 px), so a 2048-px row is two spans.
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(w, h, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let fx = prepare_fx("uvspans", "return vec4<f32>(uv, 0.25, 1.0);", READ_BAKE);
        let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "all" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        while !bake_layer(&plan, "p").want.is_done() {
            bake_frame(&gpu);
            assert!(bake_layer(&plan, "p").want.tiles() < 100, "the bake finishes");
        }
        assert_eq!(bake_layer(&plan, "p").want.tiles(), 2 * h, "two spans a row");
        run_frames(&gpu, &mut plan, &ParamOverrides::new(), 0..1);
        let bytes = render_composite(&gpu, &plan);
        let rg = |x: u32, y: u32| -> [f32; 2] {
            let at = (y * w * 8 + x * 8) as usize;
            std::array::from_fn(|c| half::f16::from_le_bytes([bytes[at + c * 2], bytes[at + c * 2 + 1]]).to_f32())
        };
        for (x, y) in [(5, 1), (1023, 3), (1024, 3), (2000, 6), (2047, 7)] {
            let (got, want) = (rg(x, y), [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32]);
            assert!((got[0] - want[0]).abs() < 2e-3 && (got[1] - want[1]).abs() < 4e-3, "({x},{y}): {got:?} vs {want:?}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// P2: an edit to `effect()` (a new shader, so a new bake key) never blanks the
    /// layer: the old bake keeps drawing until the new one lands, then swaps. A surface
    /// change (the wall dials) re-bakes the same way. P3: both legs and a TAKE share
    /// one bake (no re-bake), and the old one is freed once nothing holds it.
    #[test]
    fn an_edit_keeps_the_old_bake_drawing_until_the_new_one_lands() {
        let (dir, pack) = merge_fixture("prepare-edit");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let layer = |effect: &str| {
            memory_scene(serde_json::json!([{
                "id": "p", "select": { "region": "br" },
                "effect": prepare_fx("cells", "return vec4<f32>(0.25);", effect)
            }]))
        };
        let mut plan = PassPlan::build(&mut gpu, &pack, &layer(READ_BAKE), &registry, &dir, Carry::Fresh).unwrap();
        gpu.bakes.finish(&gpu);
        run_frames(&gpu, &mut plan, &overrides, 0..1);
        let lit = |gpu: &GpuContext, plan: &PassPlan| composite_rgb(&render_composite(gpu, plan), 96, 96)[0];
        assert!((lit(&gpu, &plan) - 0.25).abs() < 2e-3);

        // The other leg (a TAKE's rebuild, a pull) shares the very bake.
        let mirrored = PassPlan::build(&mut gpu, &pack, &layer(READ_BAKE), &registry, &dir, Carry::Mirror(&plan)).unwrap();
        assert!(Arc::ptr_eq(&bake_layer(&mirrored, "p").want, &bake_layer(&plan, "p").want), "TAKE never re-bakes");
        assert!(bake_layer(&mirrored, "p").shown.is_some(), "and draws it from its first frame");
        drop(mirrored);
        assert_eq!(gpu.bakes.alive(), 1);

        // An effect() edit: a new key, baking; the old bake draws meanwhile (doubled).
        let next = PassPlan::build(&mut gpu, &pack, &layer("return sample_prepared(uv, 0.0) * 2.0 * mask;"), &registry, &dir, Carry::Replace(&plan)).unwrap();
        plan = next;
        assert!(!bake_layer(&plan, "p").want.is_done());
        assert_eq!(gpu.bakes.alive(), 2, "the old bake, held while the new one bakes");
        for k in 1..4 {
            run_frames(&gpu, &mut plan, &overrides, k..k + 1);
            assert!((lit(&gpu, &plan) - 0.5).abs() < 2e-3, "frame {k}: never blank, {}", lit(&gpu, &plan));
            bake_frame(&gpu);
        }
        gpu.bakes.finish(&gpu);
        run_frames(&gpu, &mut plan, &overrides, 4..5);
        assert!((lit(&gpu, &plan) - 0.5).abs() < 2e-3);
        assert_eq!(gpu.bakes.alive(), 1, "swapped: the old bake is freed");

        // A surface change (the wall dials move `surface_albedo`) re-bakes, old one up.
        let mut calibration = crate::wall_model::Calibration::default();
        calibration.albedo_max += 0.5;
        gpu.set_wall_calibration(&calibration);
        run_frames(&gpu, &mut plan, &overrides, 5..6);
        assert!(!bake_layer(&plan, "p").want.is_done() && bake_layer(&plan, "p").shown.is_some());
        assert!((lit(&gpu, &plan) - 0.5).abs() < 2e-3, "a re-bake never blanks");
        gpu.bakes.finish(&gpu);
        run_frames(&gpu, &mut plan, &overrides, 6..7);
        assert!(Arc::ptr_eq(bake_layer(&plan, "p").shown.as_ref().unwrap(), &bake_layer(&plan, "p").want));
        assert_eq!(gpu.bakes.alive(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// P3's drop rule: 50 edits of a `prepare` (each a new key, some landing before the
    /// next edit, some not) leave one bake alive and the bakes' GPU bytes where one
    /// bake puts them.
    #[test]
    fn fifty_edits_leave_one_bake_alive() {
        let (dir, pack) = merge_fixture("prepare-churn");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let layer = |k: u32| {
            memory_scene(serde_json::json!([{
                "id": "p", "select": { "region": "br" },
                "effect": prepare_fx("cells", &format!("return vec4<f32>({}.0 / 100.0);", k), READ_BAKE)
            }]))
        };
        let mut plan = PassPlan::build(&mut gpu, &pack, &layer(0), &registry, &dir, Carry::Fresh).unwrap();
        gpu.bakes.finish(&gpu);
        run_frames(&gpu, &mut plan, &overrides, 0..1);
        let one = gpu.bakes.gpu_bytes();
        for k in 1..=50u32 {
            let next = PassPlan::build(&mut gpu, &pack, &layer(k), &registry, &dir, Carry::Replace(&plan)).unwrap();
            plan = next;
            // Every third edit lands before the next one; the others are overtaken.
            for _ in 0..if k % 3 == 0 { 40 } else { 1 } {
                bake_frame(&gpu);
            }
            run_frames(&gpu, &mut plan, &overrides, k..k + 1);
            assert!(gpu.bakes.alive() <= 2, "edit {k}: {} bakes alive", gpu.bakes.alive());
        }
        gpu.bakes.finish(&gpu);
        run_frames(&gpu, &mut plan, &overrides, 51..52);
        assert_eq!(gpu.bakes.alive(), 1);
        assert_eq!(gpu.bakes.gpu_bytes(), one, "flat GPU memory");
        let lit = composite_rgb(&render_composite(&gpu, &plan), 96, 96)[0];
        assert!((lit - 0.5).abs() < 2e-3, "the last edit's bake: {lit}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// P2: a bake whose total passes 1 s of GPU is refused, whether the probe priced
    /// it before a tile ran or its own timed tiles say so; a new layer with a refused
    /// bake never draws, and says why.
    #[test]
    fn a_bake_over_a_second_is_refused() {
        let (dir, pack) = merge_fixture("prepare-refuse");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let scene = |prepare: &str| {
            memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": prepare_fx("heavy", prepare, READ_BAKE) }]))
        };
        // The probe's price (the engine notes it by pipeline key): 1 ms a pixel.
        let probed = scene("return vec4<f32>(1.0);");
        let key = PassPlan::build(&mut gpu, &pack, &probed, &registry, &dir, Carry::Fresh).unwrap().layer_passes[0].pipeline_key.clone();
        gpu.bakes.note_cost(&key, 1e6);
        let mut plan = PassPlan::build(&mut gpu, &pack, &probed, &registry, &dir, Carry::Fresh).unwrap();
        let why = bake_layer(&plan, "p").want.refused().expect("refused before a tile ran");
        assert!(why.contains("belongs offline"), "{why}");
        gpu.bakes.finish(&gpu);
        run_frames(&gpu, &mut plan, &overrides, 0..2);
        assert_eq!(composite_rgb(&render_composite(&gpu, &plan), 96, 96), [0.0; 3], "never draws");
        assert_eq!(plan.bake_refusals().len(), 1);

        // Without a probe price, its own timed tiles: small ones (they don't fill the
        // GPU, so their time per pixel overstates the cost) never refuse; a big one at
        // 50 µs a pixel projects ~0.2 s on this box, fine; one at 1 ms a pixel refuses.
        let plan = PassPlan::build(&mut gpu, &pack, &scene("return vec4<f32>(0.5);"), &registry, &dir, Carry::Fresh).unwrap();
        let bake = &bake_layer(&plan, "p").want;
        bake.note_tile_ms(1000, 1000.0);
        assert!(bake.refused().is_none(), "a 1000 px tile proves nothing");
        bake.note_tile_ms(100_000, 5000.0);
        bake.note_tile_ms(100_000, 100_000.0);
        assert!(bake.refused().is_none(), "the best big tile is the cost (noise only adds time)");
        let plan = PassPlan::build(&mut gpu, &pack, &scene("return vec4<f32>(0.75);"), &registry, &dir, Carry::Fresh).unwrap();
        let bake = &bake_layer(&plan, "p").want;
        bake.note_tile_ms(100_000, 100_000.0);
        assert!(bake.refused().is_some_and(|w| w.contains("1000 ms")), "{:?}", bake.refused());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// P2: a new layer's fade-in starts when its bake lands, not while it waits.
    #[test]
    fn a_new_layer_fades_in_once_its_bake_lands() {
        let (dir, pack) = merge_fixture("prepare-fade");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let empty = memory_scene(serde_json::json!([]));
        let mut prev = PassPlan::build(&mut gpu, &pack, &empty, &registry, &dir, Carry::Fresh).unwrap();
        let fx = prepare_fx("cells", "return vec4<f32>(1.0);", READ_BAKE);
        let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Replace(&prev)).unwrap();
        plan.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut prev, ClipFadeSpec { seconds: 0.5, mode: 0 });
        run_frames(&gpu, &mut plan, &overrides, 0..3);
        let fade = plan.fades.iter().flatten().next().expect("an entering fade");
        assert!(fade.enters && fade.started.is_none(), "the fade waits for the bake");
        gpu.bakes.finish(&gpu);
        run_frames(&gpu, &mut plan, &overrides, 3..4);
        assert!(plan.fades.iter().flatten().next().is_some_and(|f| f.started.is_some()), "then starts");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A layer that doesn't keep a memory renders exactly as before: no memory, no
    /// update pass, the dummy at binding 8 (the byte-identity check of every library
    /// effect against HEAD is the strong form of this, run with `fx_still`).
    #[test]
    fn a_plain_effect_keeps_no_memory() {
        let (dir, pack) = merge_fixture("memory-none");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": inline_fx("return vec4<f32>(mask);", false) }]));
        let plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert_eq!(plan.memory_layers().count(), 0);
        assert!(gpu.pipeline_cache.values().all(|p| p.update.is_none()));
        std::fs::remove_dir_all(&dir).ok();
    }

    // ---------- shader-memory Phase 4 (M2): slots ----------

    /// An inline slots effect: `tick` and `effect` bodies (+ an optional `update`), a
    /// stable `name` (K9's effect identity) and its inputs.
    fn slots_fx(name: &str, tick: &str, update: Option<&str>, effect: &str, inputs: serde_json::Value) -> serde_json::Value {
        let update = update.map_or(String::new(), |u| format!("fn update(uv: vec2<f32>) -> vec4<f32> {{ {u} }}\n"));
        serde_json::json!({
            "inline": true,
            "name": name,
            "wgsl": format!(
                "fn tick(i: u32) -> vec4<f32> {{ {tick} }}\n{update}fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {effect} }}"
            ),
            "inputs": inputs,
        })
    }

    /// Adds 1 to x each tick, keeps its own index in y and the age it read in z, adds
    /// `dt` in w.
    const COUNT_TICK: &str = "let s = slot(i); return vec4<f32>(s.x + 1.0, f32(i), f32(slots_age()), s.w + state.dt);";
    /// Draws slot 0's count / 100 in red, `slots_age()` / 100 in green.
    const COUNT_EFFECT: &str = "return vec4<f32>(slot(0u).x / 100.0, f32(slots_age()) / 100.0, 0.0, 0.0) * mask;";

    /// Ticks + encodes `plan`'s stages (ticks and updates) for each frame, without a
    /// composite or a readback: the fast path for long runs.
    fn tick_frames(gpu: &GpuContext, plan: &mut PassPlan, overrides: &ParamOverrides, frames: std::ops::Range<u32>) {
        let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
        for k in frames {
            let ctx = FrameContext { elapsed_sec: k as f32 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
            plan.tick(gpu, &ctx, overrides, true);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            plan.encode_stages(gpu, &mut enc, &mut None);
            gpu.queue.submit(Some(enc.finish()));
            if k % 500 == 0 {
                let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            }
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Slot `i`'s value (x, y, z, w).
    fn slot_of(gpu: &GpuContext, plan: &PassPlan, layer: &str, i: usize) -> [f32; 4] {
        plan.slot_values(gpu, layer).expect("slots")[i]
    }

    /// K12: a tick doing `slot(i) + 1` counts exactly over 10 000 frames (f32, no
    /// drift), on every one of the 64 slots, each seeing its own index; `slots_age()`
    /// counts ticks from 0; `effect()` reads this frame's values; a paused clock (`dt`
    /// 0) ticks nothing.
    #[test]
    fn slots_count_exactly_over_ten_thousand_frames() {
        let (dir, pack) = merge_fixture("slots-count");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let fx = slots_fx("count", COUNT_TICK, None, COUNT_EFFECT, serde_json::json!([]));
        let scene = memory_scene(serde_json::json!([{ "id": "s", "select": { "region": "br" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert_eq!(plan.slot_layers().collect::<Vec<_>>(), ["s"]);
        assert_eq!(plan.memory_layers().count(), 0, "slots alone keep no memory");

        run_frames(&gpu, &mut plan, &overrides, 0..30); // frame 0: dt 0, then 29 ticks
        // The 30th by hand, keeping its composite (a second render of one tick would
        // tick again).
        let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
        let ctx = FrameContext { elapsed_sec: 30.0 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
        plan.tick(&gpu, &ctx, &overrides, true);
        let lit = composite_rgb(&render_composite(&gpu, &plan), 96, 96);
        assert!((lit[0] - 0.30).abs() < 1e-3 && (lit[1] - 0.29).abs() < 1e-3, "effect() reads this frame's: {lit:?}");

        tick_frames(&gpu, &mut plan, &overrides, 31..10_001);
        let values = plan.slot_values(&gpu, "s").unwrap();
        assert_eq!(values.len(), 64);
        for (i, v) in values.iter().enumerate() {
            assert_eq!([v[0], v[1], v[2]], [10_000.0, i as f32, 9_999.0], "slot {i}");
        }
        assert!((values[0][3] - 10_000.0 / 60.0).abs() < 0.05, "dt sums: {}", values[0][3]);

        let before = plan.slot_values(&gpu, "s").unwrap();
        for _ in 0..30 {
            run_frames(&gpu, &mut plan, &overrides, 10_000..10_001); // the clock holds: dt 0
        }
        assert_eq!(plan.slot_values(&gpu, "s").unwrap(), before, "paused slots hold");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K12 + K9: a same-leg rebuild keeping layer id + effect name keeps the slots
    /// (a dial, a clip, even a new target: slots have no box); a layer that doesn't
    /// draw ticks nothing (opacity 0, mute); Clear and a new effect name start them at
    /// 0; `Carry::Mirror` never shares them.
    #[test]
    fn slots_survive_dials_and_clips_and_clear_on_effect_change() {
        let (dir, pack) = merge_fixture("slots-k9");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 255, 255, 255])).save(dir.join("white.png")).unwrap();
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let inputs = serde_json::json!([{ "name": "gain", "type": "float", "default": 1.0 }, { "name": "image", "type": "image" }]);
        let layer = |name: &str, region: &str, gain: f32, clip: &str| {
            memory_scene(serde_json::json!([{
                "id": "s", "select": { "region": region },
                "effect": slots_fx(name, COUNT_TICK, None, COUNT_EFFECT, inputs.clone()),
                "params": { "gain": gain, "image": { "clip": clip } }
            }]))
        };
        let mut plan = PassPlan::build(&mut gpu, &pack, &layer("count", "br", 1.0, "gradient.png"), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..13);
        assert_eq!(slot_of(&gpu, &plan, "s", 5)[0], 12.0);
        for (what, scene) in [
            ("a dial", layer("count", "br", 0.3, "gradient.png")),
            ("a clip", layer("count", "br", 0.3, "white.png")),
            ("a new target", layer("count", "tl", 0.3, "white.png")),
        ] {
            plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Replace(&plan)).unwrap();
            assert_eq!(slot_of(&gpu, &plan, "s", 5)[0], 12.0, "{what} keeps the slots");
        }
        overrides.set("s", LAYER_OPACITY, 0.0);
        run_frames(&gpu, &mut plan, &overrides, 13..20);
        overrides.set("s", LAYER_OPACITY, 1.0);
        overrides.set("s", LAYER_MUTE, 1.0);
        run_frames(&gpu, &mut plan, &overrides, 20..30);
        overrides.clear("s", LAYER_MUTE);
        assert_eq!(slot_of(&gpu, &plan, "s", 5)[0], 12.0, "a layer that doesn't draw ticks nothing");
        run_frames(&gpu, &mut plan, &overrides, 30..36);
        assert_eq!(slot_of(&gpu, &plan, "s", 5)[..3], [18.0, 5.0, 17.0], "and resumes where it waited");

        let mirrored = PassPlan::build(&mut gpu, &pack, &layer("count", "tl", 0.3, "white.png"), &registry, &dir, Carry::Mirror(&plan)).unwrap();
        assert_eq!(slot_of(&gpu, &mirrored, "s", 5)[0], 0.0, "the other leg never shares slots");

        assert!(plan.clear_memory("s") && !plan.clear_memory("nope"), "Clear reaches a slots-only layer");
        run_frames(&gpu, &mut plan, &overrides, 36..37);
        assert_eq!(slot_of(&gpu, &plan, "s", 5)[..3], [1.0, 5.0, 0.0], "Clear: counts from 0, slots_age restarts");

        plan = PassPlan::build(&mut gpu, &pack, &layer("other", "tl", 0.3, "white.png"), &registry, &dir, Carry::Replace(&plan)).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 37..38);
        assert_eq!(slot_of(&gpu, &plan, "s", 5)[..3], [1.0, 5.0, 0.0], "a new effect name starts at 0");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K10 for slots, unchanged: when a TAKE's ramp starts, design's slots copy live's
    /// for the same layer + effect, and start at 0 for a layer or effect live lacks.
    #[test]
    fn take_keeps_lives_slots_for_the_same_effect_and_starts_new_ones_at_zero() {
        let (dir, pack) = merge_fixture("slots-take");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, true, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let inputs = serde_json::json!([{ "name": "gain", "type": "float", "default": 1.0 }]);
        let layers = |name: &str, gain: f32, extra: bool| {
            let mut l = vec![serde_json::json!({
                "id": "s", "select": { "region": "br" },
                "effect": slots_fx(name, COUNT_TICK, None, COUNT_EFFECT, inputs.clone()), "params": { "gain": gain }
            })];
            if extra {
                l.push(serde_json::json!({ "id": "n", "select": { "region": "tl" }, "effect": slots_fx("count", COUNT_TICK, None, COUNT_EFFECT, inputs.clone()) }));
            }
            memory_scene(serde_json::Value::Array(l))
        };
        let mut live = PassPlan::build(&mut gpu, &pack, &layers("count", 1.0, false), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut live, &overrides, 0..31);

        // Design was edited a while ago and ticked on its own.
        let mut design = PassPlan::build(&mut gpu, &pack, &layers("count", 0.5, true), &registry, &dir, Carry::Mirror(&live)).unwrap();
        run_frames(&gpu, &mut design, &overrides, 0..7);
        design.seed_memory_from(&gpu, &live);
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        assert_eq!(slot_of(&gpu, &design, "s", 0)[0], 30.0, "a dial tweak keeps live's");
        run_frames(&gpu, &mut design, &overrides, 7..8);
        assert_eq!(slot_of(&gpu, &design, "s", 0)[..3], [31.0, 0.0, 30.0], "and carries on, age included");
        assert_eq!(slot_of(&gpu, &design, "n", 0)[..3], [1.0, 0.0, 0.0], "a layer new to live starts at 0");

        let mut other = PassPlan::build(&mut gpu, &pack, &layers("swirl", 1.0, false), &registry, &dir, Carry::Mirror(&live)).unwrap();
        run_frames(&gpu, &mut other, &overrides, 0..10);
        other.seed_memory_from(&gpu, &live);
        run_frames(&gpu, &mut other, &overrides, 10..11);
        assert_eq!(slot_of(&gpu, &other, "s", 0)[0], 1.0, "a changed effect name starts at 0");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K12 order: tick → update(s) → effect. The tick runs once a frame however many
    /// steps the memory takes (M3), inside it `sample_feedback` is last frame's memory,
    /// and every update step reads this frame's slots. It runs with the LayerParams of
    /// the layer's first region (`region_index` 0 of `region_count`).
    #[test]
    fn a_tick_runs_once_a_frame_before_the_updates() {
        let (dir, pack) = merge_fixture("slots-order");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let tick = "let s = slot(i); return vec4<f32>(s.x + 1.0, sample_feedback(vec2<f32>(0.5)).g, f32(region_index()), f32(region_count()));";
        let update = "let m = sample_feedback(uv); return vec4<f32>(slot(0u).x, m.g + 1.0, 0.0, 0.0);";
        for steps in [1u32, 2] {
            let mut fx = slots_fx(&format!("order{steps}"), tick, Some(update), "return vec4<f32>(0.0);", serde_json::json!([]));
            fx["memory"] = serde_json::json!({ "steps": steps, "scale": 0.5 });
            let scene = memory_scene(serde_json::json!([{ "id": "m", "select": { "group": "whole" }, "effect": fx }]));
            let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
            run_frames(&gpu, &mut plan, &overrides, 0..11); // 10 frames that tick
            let s = slot_of(&gpu, &plan, "m", 0);
            let n = 10.0;
            assert_eq!(s[0], n, "{steps} steps: one tick a frame");
            assert_eq!(s[1], (n - 1.0) * steps as f32, "{steps} steps: tick reads last frame's memory");
            assert_eq!([s[2], s[3]], [0.0, 2.0], "the first region's LayerParams");
            // Every region's update wrote this frame's count (texels no region covers stay 0).
            assert_eq!(channel_range(&gpu, &plan, "m", 0).1, n, "{steps} steps: updates read this frame's slots");
            assert_eq!(channel_range(&gpu, &plan, "m", 1).1, n * steps as f32);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// K12's sanitizer: a tick returning NaN or Inf leaves 0; a runaway value stops at
    /// ±1e30 (not K6's ±65 000: counters and pixel positions must pass that).
    #[test]
    fn a_nan_tick_leaves_zero_and_big_values_pass() {
        let (dir, pack) = merge_fixture("slots-nan");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let overrides = ParamOverrides::new();
        let bad = "let z = state.dt * 0.0; return vec4<f32>(z / z, 1.0 / z, 1.0e35 * (state.dt + 1.0), 100000.0);";
        let fx = slots_fx("nan", bad, None, "return vec4<f32>(0.0);", serde_json::json!([]));
        let scene = memory_scene(serde_json::json!([{ "id": "s", "select": { "region": "br" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..3);
        assert_eq!(slot_of(&gpu, &plan, "s", 7), [0.0, 0.0, 1.0e30, 100_000.0]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The probe prices a slots effect with its tick (and its updates): a slots +
    /// memory effect probes to a verdict without a wgpu validation error.
    #[test]
    fn the_probe_runs_a_tick() {
        let (dir, pack) = merge_fixture("slots-probe");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let tick = "return slot(i) + vec4<f32>(state.dt);";
        let update = "return sample_feedback(uv) * 0.5 + slot(0u);";
        let fx = slots_fx("probed", tick, Some(update), "return sample_feedback(uv) * slot(1u).x * mask;", serde_json::json!([]));
        let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": fx }]));
        let plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        let key = plan.layer_passes[0].pipeline_key.clone();
        assert!(gpu.pipeline_cache.get(&key).is_some_and(|p| p.tick.is_some() && p.update.is_some()));
        let identity = plan.layer_passes[0].identity;
        let spec = crate::probe::ProbeItemSpec {
            key: key.clone(),
            cache_key: key,
            label: "probed".into(),
            layer_params: LayerParamsGpu::build(0, 0, &identity, &[], &[]),
            memory: MemoryShape::ONE,
            thumbnail: true,
        };
        let mut session = crate::probe::ProbeSession::new(&gpu, 128, 128, vec![spec], false, 0.1);
        while !session.step(&gpu, None, std::time::Duration::from_millis(50)) {}
        let result = session.finalize(Some(0.1), &crate::probe::ProbeThresholds::new());
        assert_eq!(result.verdicts.len(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A layer without `tick` keeps no slots and binds the 1×1 dummy (bit-identity of
    /// every library effect against HEAD is the strong form, run with `fx_still`).
    #[test]
    fn a_plain_effect_keeps_no_slots() {
        let (dir, pack) = merge_fixture("slots-none");
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": inline_fx("return vec4<f32>(mask);", false) }]));
        let plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert_eq!(plan.slot_layers().count(), 0);
        assert!(gpu.pipeline_cache.values().all(|p| p.tick.is_none()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fnv1a_is_stable() {
        // Pinned value — if this changes, every scene's region_seed and pick
        // history changes with it. Do not "fix" the constant; fix the code.
        assert_eq!(fnv1a("leaf_01"), 0xd237_6961);
    }

    #[test]
    fn seed01_in_unit_range_and_distinct() {
        let a = seed01("leaf_01");
        let b = seed01("leaf_02");
        assert!((0.0..1.0).contains(&a));
        assert!((0.0..1.0).contains(&b));
        assert_ne!(a, b);
    }

    #[test]
    fn pick_choice_is_deterministic_and_in_range() {
        let seed = fnv1a("bloom");
        for cycle in 0..1000u64 {
            let c = pick_choice(seed, cycle, 20);
            assert!(c < 20);
            assert_eq!(c, pick_choice(seed, cycle, 20));
        }
        // Sanity: over 1000 cycles a 20-member pick should touch most members.
        let mut hit = [false; 20];
        for cycle in 0..1000u64 {
            hit[pick_choice(seed, cycle, 20)] = true;
        }
        assert!(hit.iter().filter(|h| **h).count() >= 18);
    }

    #[test]
    fn pick_choice_degenerate_sets() {
        assert_eq!(pick_choice(fnv1a("x"), 7, 0), 0);
        assert_eq!(pick_choice(fnv1a("x"), 7, 1), 0);
    }

    /// Surface reads (shader-memory S1–S4) against their sources, on a 64×32 pack
    /// whose one region `a` is the left half (x < 32): the lit crop is two greys
    /// on the region and white "sky" beside it; the show folder holds every catalog
    /// map. One effect, `probe`, returns the read its `which` dial picks.
    #[test]
    fn surface_reads_match_their_sources() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("no adapter — skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!("wzrd-surface-reads-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let fx = dir.join("effects").join("probe");
        std::fs::create_dir_all(&fx).unwrap();
        image::GrayImage::from_fn(64, 32, |x, _| image::Luma([if x < 32 { 255 } else { 0 }])).save(dir.join("a.png")).unwrap();
        // Region: 150 on the left quarter, 220 on the second; sky 255.
        let tone = |x: u32| if x < 16 { 150u8 } else if x < 32 { 220 } else { 255 };
        image::RgbaImage::from_fn(64, 32, |x, _| image::Rgba([tone(x), tone(x), tone(x), 255])).save(dir.join("surface_lit.png")).unwrap();
        std::fs::write(
            dir.join("pack.json"),
            r#"{"version":1,"projector_resolution":[64,32],"surface_lit":"surface_lit.png","regions":[{"id":"a","mask":"a.png"}]}"#,
        )
        .unwrap();
        // Every catalog map, each its own pattern, so a wrong layer can't pass.
        let cond = dir.join(crate::surface::FOLDER);
        std::fs::create_dir_all(&cond).unwrap();
        let map_px = |i: u32, x: u32, y: u32| -> [u8; 4] {
            [((x * 7 + i * 31) % 256) as u8, ((y * 13 + i * 17) % 256) as u8, ((x + y + i * 5) * 3 % 256) as u8, 255]
        };
        let ids: Vec<(String, u32)> = crate::surface::catalog().iter().map(|m| (m.id.clone(), m.index)).collect();
        for (id, i) in &ids {
            image::RgbaImage::from_fn(64, 32, |x, y| image::Rgba(map_px(*i, x, y))).save(cond.join(format!("{id}.png"))).unwrap();
        }
        let write_index = |pack: &str| {
            let all: Vec<&str> = ids.iter().map(|(id, _)| id.as_str()).collect();
            std::fs::write(cond.join("maps.json"), serde_json::json!({ "pack": pack, "maps": all }).to_string()).unwrap();
        };
        write_index(".");
        std::fs::write(
            fx.join("descriptor.json"),
            r#"{"name":"probe","inputs":[{"name":"which","type":"float","default":0,"min":0,"max":9},{"name":"map","type":"float","default":0,"min":0,"max":31}]}"#,
        )
        .unwrap();
        std::fs::write(
            fx.join("shader.wgsl"),
            "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
                let w = u32(f_param(0u));
                if (w == 0u) { return vec4<f32>(surface_lit(uv, 6.0 / state.resolution.y), 1.0); }
                if (w == 1u) { return vec4<f32>(surface_albedo(uv, 0.0), 1.0); }
                if (w == 2u) { return conditioning(u32(f_param(1u)), uv, 0.0); }
                if (w == 3u) { let d = region_sdf(uv); return vec4<f32>(max(d, 0.0), max(-d, 0.0), region_inset(uv), 1.0); }
                return vec4<f32>(f32(conditioning_bound(MAP_EDGES_CANNY)), surface_depth(uv, 0.0), 0.0, 1.0);
            }\n",
        )
        .unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        gpu.ensure_conditioning(&dir, &pack);
        let registry = EffectRegistry::new(Some(dir.join("effects")));
        let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
        let ctx = FrameContext { elapsed_sec: 1.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
        let scene = |which: u32, map: u32| {
            SceneFile::parse(
                &serde_json::json!({ "version": 1, "pack": ".", "layers": [{ "id": "p", "select": { "region": "a" },
                    "effect": "probe", "params": { "which": which, "map": map } }] })
                .to_string(),
            )
            .unwrap()
        };
        let px = |bytes: &[u8], x: usize, y: usize| -> [f32; 4] {
            let at = (y * 64 + x) * 8;
            std::array::from_fn(|c| half::f16::from_bits(u16::from_le_bytes([bytes[at + c * 2], bytes[at + c * 2 + 1]])).to_f32())
        };
        let render = |gpu: &mut GpuContext, plan: &mut PassPlan| {
            plan.tick(gpu, &ctx, &overrides, true);
            render_composite(gpu, plan)
        };
        let mut build = |gpu: &mut GpuContext, which: u32, map: u32| {
            let mut plan = PassPlan::build(gpu, &pack, &scene(which, map), &registry, &dir, Carry::Fresh).unwrap();
            assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
            let bytes = render(gpu, &mut plan);
            (plan, bytes)
        };
        let lin = |v: u8| crate::surface::tests::srgb(v);

        // A blurred read beside the region edge keeps the wall's tone: the white sky
        // beyond x = 32 carries weight 0.02, so it barely leaks in.
        let (_, b) = build(&mut gpu, 0, 0);
        let near_edge = px(&b, 29, 16)[0];
        assert!((near_edge - lin(220)).abs() < 0.04 * lin(220), "blur took in the sky: {near_edge} vs {}", lin(220));

        // `surface_albedo` = the wall model's `wall_albedo` of the lit crop: reflectance
        // over the wall's luminance under the regions (contrast 1, cap 2.5).
        let wall_luma = gpu.surface.flags().bundle.wall_luma;
        assert!((wall_luma - (lin(150) + lin(220)) / 2.0).abs() < 0.03, "wall luma {wall_luma}");
        let (_, b) = build(&mut gpu, 1, 0);
        for (x, v) in [(8, 150u8), (24, 220)] {
            let want = (lin(v) / wall_luma).clamp(0.0, 2.5);
            assert!((px(&b, x, 16)[0] - want).abs() < 0.01 * want.max(1.0), "albedo at {x}: {:?} vs {want}", px(&b, x, 16));
        }

        // Every catalog map reads its PNG's stored values at texel centres.
        for (_, i) in &ids {
            let (_, b) = build(&mut gpu, 2, *i);
            for (x, y) in [(3usize, 5usize), (20, 30), (31, 0)] {
                let got = px(&b, x, y);
                let want = map_px(*i, x as u32, y as u32);
                for c in 0..3 {
                    assert!((got[c] - want[c] as f32 / 255.0).abs() < 1.5 / 255.0, "map {i} at ({x},{y}) ch {c}: {got:?} vs {want:?}");
                }
            }
        }

        // Region distance: + inside, − outside, canvas heights (one px = 1/32).
        let (_, b) = build(&mut gpu, 3, 0);
        let inside = px(&b, 10, 16);
        assert!((inside[0] - 21.5 / 32.0).abs() < 1.5 / 32.0, "sdf inside {inside:?}");
        assert!(inside[2] > 0.5 && inside[2] <= 1.0, "inset {inside:?}");

        // An index naming another pack: every map reads absent.
        write_index("../elsewhere");
        gpu.ensure_conditioning(&dir, &pack);
        let (_, b) = build(&mut gpu, 4, 0);
        assert_eq!(px(&b, 8, 16)[0], 0.0, "maps of another pack read absent");
        assert_eq!(px(&b, 8, 16)[1], 0.0, "no depth map yet");

        // Live landing: the index rewritten (and a depth map arriving with it) after
        // the plan was built reaches it without a rebuild, through poll + surface_landed.
        gpu.surface.async_loads = true;
        let (mut plan, _) = build(&mut gpu, 4, 0);
        image::ImageBuffer::<image::Luma<u16>, _>::from_pixel(64, 32, image::Luma([32768])).save(dir.join(DEPTH_FILE)).unwrap();
        write_index(".");
        gpu.ensure_conditioning(&dir, &pack);
        gpu.ensure_surface_bundle(&pack);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let mut rebind = false;
        while !gpu.surface.settled() && std::time::Instant::now() < deadline {
            rebind |= gpu.poll_surface();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(gpu.surface.settled() && rebind, "the loads landed");
        plan.surface_landed(&gpu);
        let b = render(&mut gpu, &mut plan);
        assert_eq!(px(&b, 8, 16)[0], 1.0, "maps present again");
        assert!((px(&b, 8, 16)[1] - 0.5).abs() < 1e-3, "depth landed: {:?}", px(&b, 8, 16));
        gpu.surface.async_loads = false;
        std::fs::remove_dir_all(&dir).ok();
    }
}
