//! Feeds: named pictures the engine renders outside either leg.
//!
//! A feed is a small [`PassPlan`] of its own that draws a whole piece (a set of
//! scene layers) into a canvas-sized texture ([`GpuContext::feed_target`]). An
//! ordinary scene layer, the **reader**, shows it with `image: { feed: "<name>" }`.
//! So a piece can swap with neither leg rebuilding, both legs read one moving
//! picture (a TAKE crossfades two composites holding the same thing), and the
//! reader's own fader and effect control the whole piece with no code here.
//!
//! - `feed.cue`: compile new shaders on the shadow device (`warm.rs`) and open the
//!   clips on a worker, then build the plan in [`Feeds::step_cues`]. Its own pending
//!   slot, because the design leg's `pending_apply` holds one apply and a newer edit
//!   supersedes it. No probe: the caller measured the piece, and the probe's
//!   machinery is about entering design.
//! - `feed.go`: a pointer swap ([`PassPlan::take_over`]), on the next bar by default.
//!   `id: null` clears the target, or KILL would freeze the last frame.
//! - Each frame: [`Feeds::tick`] after the legs, on live's clock; [`Feeds::encode`]
//!   first in the encoder, only when a rendered leg's reader draws.
//! - `param.set {feed, layer, param, value}`: a dial, fader or mute on one layer of
//!   the playing piece ([`FeedKnobs`]). Written inline like every knob; the values
//!   belong to the piece, so a new `go` starts clean.
//!
//! General-purpose on purpose: nothing here knows who cues or why.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::Sender;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::compositor::{resolve_effect_def, Carry, PassPlan, LAYER_BYPASS, LAYER_MUTE, LAYER_OPACITY, RETIRED_LAYER_PINS};
use crate::drivers::{ClipFade, ClipFadeSpec, FrameContext, ParamOverrides};
use crate::effects::{EffectKind, EffectRegistry, InputSlot, LayerEffect};
use crate::gpu::GpuContext;
use crate::gpu_timing::GpuTimer;
use crate::pack::LoadedPack;
use crate::perf::GpuPass;
use crate::scene::{resolve_selector, EffectRef, LayerSpec, SceneFile};
use crate::telemetry::Bus;
use crate::video::{ClipWindow, ImageSource};

/// A compile on the real device taking this long means the shadow device's work
/// didn't reach the OS shader cache (it normally takes about 0.5 ms).
const COLD_COMPILE_WARN_MS: f32 = 5.0;

/// A fader drag writes at about 40 Hz and the channel's payload is mostly the same
/// each time: it carries a stream of knob writes at this interval, the last one always.
const KNOB_EMIT_INTERVAL: Duration = Duration::from_millis(200);

type Reply = Sender<Result<Value, String>>;

/// `feed.cue { name, id, dir, layers }`: `dir` is what the piece's relative clip
/// paths resolve against, `layers` a scene's `layers` array.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cue {
    pub name: String,
    pub id: String,
    pub dir: PathBuf,
    pub layers: Value,
}

/// `feed.go { name, id, fade_s?, mode?, quantize? }`. `id` has to be there: left out by
/// mistake, an `Option` would read as null and clear the wall. `mode` names a clip-fade
/// mode ([`ClipFade::MODE_NAMES`]), defaulting to the master's.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Go {
    pub name: String,
    pub id: Value,
    #[serde(default)]
    pub fade_s: Option<f32>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub quantize: Option<String>,
}

/// What the legs mean for the feeds this frame.
pub struct Legs<'a> {
    pub live: Option<&'a PassPlan>,
    pub live_rendered: bool,
    pub design: Option<&'a PassPlan>,
    pub design_rendered: bool,
}

/// A plan on a feed. `id: None` is the empty plan a clear fades out on.
struct Piece {
    id: Option<String>,
    plan: PassPlan,
    /// Its layers as the `feeds` channel shows them (see [`expand`]).
    layers: Vec<Value>,
    knobs: Arc<PieceKnobs>,
}

/// One piece's operator state. Its own, not the feed's: a new `go` starts clean, one
/// fading out keeps what the operator did to it, and two pieces can share a layer id.
struct PieceKnobs {
    /// Layer or stage id -> what `param.set` may write on it.
    dials: Dials,
    overrides: Arc<ParamOverrides>,
}

type Dials = HashMap<String, HashSet<String>>;

impl Default for PieceKnobs {
    fn default() -> Self {
        Self { dials: Dials::new(), overrides: ParamOverrides::new() }
    }
}

/// The playing piece on each feed, for `param.set {feed, layer, param, value}`. Shared
/// with the RPC surface because a knob write doesn't hop to the render thread: a plain
/// Tauri command runs on the UI's main thread and would wait a frame for each fader step.
#[derive(Default)]
pub struct FeedKnobs {
    playing: RwLock<HashMap<String, Arc<PieceKnobs>>>,
    /// A write the `feeds` channel hasn't carried yet.
    moved: AtomicBool,
}

impl FeedKnobs {
    /// `value: None` clears. Errors name what's missing and change nothing.
    pub fn set(&self, feed: &str, layer: &str, param: &str, value: Option<f32>) -> Result<(), String> {
        let playing = self.playing.read().expect("feed knobs lock");
        let piece = playing.get(feed).ok_or_else(|| format!("param.set: feed {feed:?} has no piece playing"))?;
        let dials = piece
            .dials
            .get(layer)
            .ok_or_else(|| format!("param.set: the piece on feed {feed:?} has no layer {layer:?}"))?;
        // A pin the engine retired (an older client still sends it): accepted, ignored.
        if RETIRED_LAYER_PINS.contains(&param) {
            return Ok(());
        }
        if !dials.contains(param) {
            return Err(format!("param.set: layer {layer:?} on feed {feed:?} has no dial {param:?}"));
        }
        match value {
            Some(v) => piece.overrides.set(layer, param, v),
            None => {
                piece.overrides.clear(layer, param);
            }
        }
        self.moved.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// A `go` landed: writes now reach what's playing, or are refused.
    fn follow(&self, feed: &str, playing: Option<&Piece>) {
        let mut table = self.playing.write().expect("feed knobs lock");
        match playing.filter(|p| p.id.is_some()) {
            Some(piece) => table.insert(feed.to_string(), Arc::clone(&piece.knobs)),
            None => table.remove(feed),
        };
    }
}

/// A piece's clips being opened on a worker: (run entry, result) once done. Build on
/// the render thread would hold a frame for all of them (`feed-cue` bench).
struct Opening {
    index: Vec<usize>,
    rx: crossbeam_channel::Receiver<Vec<Result<ImageSource>>>,
    done: Option<Vec<(usize, Result<ImageSource>)>>,
}

impl Opening {
    fn start(gpu: &GpuContext, jobs: Vec<(usize, (PathBuf, f64, ClipWindow))>) -> Option<Self> {
        let (index, jobs): (Vec<usize>, Vec<_>) = jobs.into_iter().unzip();
        let rx = ImageSource::spawn_open_many(gpu, jobs)?;
        Some(Self { index, rx, done: None })
    }

    /// Finished, or gone: a worker that died leaves `done` empty and the build opens
    /// in line, the old cost.
    fn poll(&mut self) -> bool {
        use crossbeam_channel::TryRecvError;
        if self.done.is_some() {
            return true;
        }
        let results = match self.rx.try_recv() {
            Ok(results) => results,
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => Vec::new(),
        };
        self.done = Some(std::mem::take(&mut self.index).into_iter().zip(results).collect());
        true
    }
}

/// A `feed.cue` waiting for its shaders and clips.
struct PendingCue {
    id: String,
    dir: PathBuf,
    scene: SceneFile,
    /// Every user pipeline the piece draws with: the GC keeps these meanwhile, or
    /// the build would compile them again on the render thread.
    keys: Vec<String>,
    /// The ones the cache didn't hold, as (key, wgsl).
    new: Vec<(String, std::sync::Arc<crate::gpu::EffectSource>)>,
    layers: Vec<Value>,
    dials: Dials,
    waiting: HashSet<String>,
    error: Option<String>,
    opening: Option<Opening>,
    reply: Reply,
    started: Instant,
}

/// A `feed.go` that hasn't landed yet.
struct PendingGo {
    /// `None` clears.
    id: Option<String>,
    fade_s: f32,
    /// The fade's mode; `None` is the clip-fade master's when it lands.
    mode: Option<u32>,
    /// Lands when the bar index leaves this one (promote's check). `None`: next tick.
    armed_bar: Option<u64>,
    /// A clear with a fade: the empty plan the old piece retires on. Built here,
    /// where the GPU context is mutable, not when it lands.
    empty: Option<PassPlan>,
}

#[derive(Default)]
struct Feed {
    /// The render target, also in `GpuContext`. Set when a first piece lands.
    target: Option<Arc<Mutex<ImageSource>>>,
    playing: Option<Piece>,
    cued: Option<Piece>,
    cueing: Option<PendingCue>,
    going: Option<PendingGo>,
    /// The live leg's reader draws: someone is watching the wall. What the channel
    /// last said, and this frame's finding.
    reading: bool,
    read_live: bool,
    /// A rendered leg's reader draws, so this frame renders the feed.
    demanded: bool,
    /// The frame's encode rendered it, so `after_submit` has slots to hand back.
    rendered: bool,
    /// Nothing plays any more, but the target still holds a picture.
    clear_target: bool,
}

/// Every feed, by name. Empty costs a few branches a frame.
pub struct Feeds {
    feeds: BTreeMap<String, Feed>,
    /// The `feeds` channel owes an emit. Starts true: it's sticky, so a client that
    /// subscribes before the first cue hears "no feeds", not silence.
    dirty: bool,
    knobs: Arc<FeedKnobs>,
    last_emit: Instant,
}

impl Default for Feeds {
    fn default() -> Self {
        Self { feeds: BTreeMap::new(), dirty: true, knobs: Arc::default(), last_emit: Instant::now() }
    }
}

impl Feeds {
    /// The RPC surface's handle on the playing pieces' knobs.
    pub fn knobs(&self) -> Arc<FeedKnobs> {
        Arc::clone(&self.knobs)
    }

    /// Validate a cue and send its new shaders to the shadow device. Bad pieces are
    /// answered here. A newer cue on a feed supersedes one still compiling.
    pub fn cue(
        &mut self,
        cue: Cue,
        reply: Reply,
        gpu: &GpuContext,
        pack: &LoadedPack,
        registry: &EffectRegistry,
        precompiler: &crate::warm::Precompiler,
    ) {
        let label = format!("feed.cue {:?} {:?}", cue.name, cue.id);
        if cue.name.trim().is_empty() || cue.id.trim().is_empty() {
            let _ = reply.send(Err("feed.cue: name and id must be non-empty".to_string()));
            return;
        }
        let prepared = prepare(&cue, gpu, pack, registry).and_then(|(scene, keys, new)| {
            let (layers, dials) = expand(&scene, &cue.layers, registry)?;
            Ok((scene, keys, new, layers, dials))
        });
        let (scene, keys, new, layers, dials) = match prepared {
            Ok(prepared) => prepared,
            Err(e) => {
                let _ = reply.send(Err(format!("{label}: {e:#}")));
                return;
            }
        };
        for (key, wgsl) in &new {
            precompiler.submit(key, wgsl);
        }
        let opening = Opening::start(gpu, crate::compositor::fresh_image_jobs(&scene, pack, registry, &cue.dir));
        let pending = PendingCue {
            id: cue.id,
            dir: cue.dir,
            scene,
            keys,
            waiting: new.iter().map(|(k, _)| k.clone()).collect(),
            new,
            layers,
            dials,
            error: None,
            opening,
            reply,
            started: Instant::now(),
        };
        let feed = self.feeds.entry(cue.name).or_default();
        if let Some(old) = feed.cueing.replace(pending) {
            let _ = old.reply.send(Err(format!("{label}: superseded by a newer feed.cue on this feed")));
        }
    }

    /// A background compile finished (`Core::drain_precompiler`).
    pub fn shader_compiled(&mut self, key: &str, error: Option<&str>) {
        for pending in self.feeds.values_mut().filter_map(|f| f.cueing.as_mut()) {
            if pending.waiting.remove(key) && pending.error.is_none() {
                pending.error = error.map(str::to_string);
            }
        }
    }

    /// Finish at most one cue whose shaders and clips are ready: compile on the real
    /// device (now about 0.5 ms each), build, answer. True when a plan landed, so the
    /// caller GCs the pipelines of whatever it replaced.
    pub fn step_cues(&mut self, gpu: &mut GpuContext, pack: &LoadedPack, registry: &EffectRegistry) -> bool {
        let Some((name, feed)) = self.feeds.iter_mut().find(|(_, f)| {
            f.cueing.as_ref().is_some_and(|c| c.waiting.is_empty())
        }) else {
            return false;
        };
        let cue = feed.cueing.as_mut().expect("found above");
        if cue.error.is_none() && !cue.opening.as_mut().is_none_or(Opening::poll) {
            return false;
        }
        let mut cue = feed.cueing.take().expect("found above");
        let label = format!("feed.cue {name:?} {:?}", cue.id);
        match build_piece(&mut cue, gpu, pack, registry) {
            Ok(plan) => {
                let warnings = plan.warnings.clone();
                for w in &warnings {
                    log::warn!("{label}: {w}");
                }
                feed.target = Some(gpu.feed_target(name));
                let knobs = Arc::new(PieceKnobs { dials: std::mem::take(&mut cue.dials), overrides: ParamOverrides::new() });
                feed.cued = Some(Piece { id: Some(cue.id.clone()), plan, layers: std::mem::take(&mut cue.layers), knobs });
                self.dirty = true;
                let ms = cue.started.elapsed().as_secs_f32() * 1000.0;
                log::info!("{label}: ready in {ms:.1} ms");
                let _ = cue.reply.send(Ok(json!({
                    "ok": true,
                    "name": name,
                    "id": cue.id,
                    "warnings": warnings,
                    "ms": ms,
                })));
                true
            }
            Err(e) => {
                log::warn!("{label} failed: {e:#}");
                let _ = cue.reply.send(Err(format!("{label}: {e:#}")));
                false
            }
        }
    }

    /// `feed.go`: checked now, lands on a tick. A newer go replaces a pending one.
    pub fn go(
        &mut self,
        go: Go,
        bar: u64,
        default_fade_s: f32,
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        registry: &EffectRegistry,
    ) -> Result<Value, String> {
        let id = match &go.id {
            Value::Null => None,
            Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
            other => return Err(format!("feed.go: id must be a piece id or null to clear, got {other}")),
        };
        let fade_s = go.fade_s.unwrap_or(default_fade_s);
        if !fade_s.is_finite() || fade_s < 0.0 {
            return Err("feed.go: fade_s must be finite and >= 0".to_string());
        }
        let mode = match go.mode.as_deref() {
            None => None,
            Some(name) => match ClipFade::MODE_NAMES.iter().position(|m| *m == name) {
                Some(i) => Some(i as u32),
                None => return Err(format!("feed.go: unknown mode {name:?} ({:?})", ClipFade::MODE_NAMES)),
            },
        };
        let armed_bar = match go.quantize.as_deref() {
            None | Some("bar") => Some(bar),
            Some("now") => None,
            Some(other) => return Err(format!("feed.go: unknown quantize {other:?} (\"bar\" | \"now\")")),
        };
        if let Some(id) = &id {
            let feed = self.feeds.get(&go.name);
            let cued = feed.and_then(|f| f.cued.as_ref()).and_then(|p| p.id.as_deref());
            let playing = feed.and_then(|f| f.playing.as_ref()).and_then(|p| p.id.as_deref());
            if cued != Some(id.as_str()) {
                // A retried go, after a lost reply: what it asked for already happened.
                if playing == Some(id.as_str()) && feed.is_some_and(|f| f.going.is_none()) {
                    return Ok(json!({ "ok": true, "state": "playing" }));
                }
                return Err(format!(
                    "feed.go: feed {:?} has no cued piece {id:?} (cued: {cued:?}), feed.cue it first",
                    go.name
                ));
            }
        }
        let empty = match (&id, fade_s > 0.0) {
            (None, true) => Some(empty_plan(gpu, pack, registry).map_err(|e| format!("feed.go: {e:#}"))?),
            _ => None,
        };
        let state = if armed_bar.is_some() { "pending" } else { "now" };
        let feed = self.feeds.entry(go.name).or_default();
        feed.going = Some(PendingGo { id, fade_s, mode, armed_bar, empty });
        Ok(json!({ "ok": true, "state": state }))
    }

    /// The frame's feed work: note who reads what, land any `go`, tick the plans.
    pub fn tick(&mut self, gpu: &GpuContext, ctx: &FrameContext, legs: Legs<'_>, bar: u64, mode: u32, bus: &Bus) {
        for feed in self.feeds.values_mut() {
            feed.read_live = false;
            feed.demanded = false;
        }
        let (feeds, dirty) = (&mut self.feeds, &mut self.dirty);
        for (plan, rendered, live) in [
            (legs.live, legs.live_rendered, true),
            (legs.design, legs.design_rendered, false),
        ] {
            let Some(plan) = plan else { continue };
            plan.drawn_feeds(&mut |name| {
                if !feeds.contains_key(name) {
                    feeds.insert(name.to_string(), Feed::default());
                    *dirty = true;
                }
                let feed = feeds.get_mut(name).expect("inserted above");
                feed.demanded |= rendered;
                feed.read_live |= live;
            });
        }
        let clock = ctx.elapsed_sec as f64;
        for (name, feed) in &mut self.feeds {
            if feed.reading != feed.read_live {
                feed.reading = feed.read_live;
                self.dirty = true;
            }
            let due = feed.going.as_ref().is_some_and(|g| g.armed_bar.is_none_or(|armed| armed != bar));
            if due {
                let go = feed.going.take().expect("checked above");
                feed.land(name, go, clock, mode);
                self.knobs.follow(name, feed.playing.as_ref());
                self.dirty = true;
            }
            if let Some(piece) = feed.playing.as_mut() {
                piece.plan.tick(gpu, ctx, &piece.knobs.overrides, feed.demanded);
                if piece.id.is_none() && !piece.plan.is_fading() {
                    feed.playing = None;
                    feed.clear_target = true;
                }
            }
        }
        if self.knobs.moved.load(Ordering::Relaxed) && self.last_emit.elapsed() >= KNOB_EMIT_INTERVAL {
            self.dirty = true;
        }
        if std::mem::take(&mut self.dirty) {
            // Before the snapshot: a write racing it sets this again and gets its own emit.
            self.knobs.moved.store(false, Ordering::Relaxed);
            self.last_emit = Instant::now();
            bus.emit("feeds", self.snapshot());
        }
    }

    /// First in the frame, on both render paths: each demanded feed's uploads,
    /// stages, then its composite into its target.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, timer: &mut Option<GpuTimer>) {
        for feed in self.feeds.values_mut() {
            feed.rendered = false;
            let Some(target) = feed.target.as_ref() else { continue };
            let target = target.lock().unwrap_or_else(|e| e.into_inner());
            match feed.playing.as_mut().filter(|_| feed.demanded) {
                Some(piece) => {
                    piece.plan.encode_uploads(gpu, encoder);
                    piece.plan.encode_stages(gpu, encoder, timer);
                    let writes = timer.as_mut().and_then(|t| t.writes(GpuPass::Feeds));
                    piece.plan.encode_composite(gpu, encoder, target.view(), writes);
                    feed.rendered = true;
                    feed.clear_target = false;
                }
                None if feed.clear_target => {
                    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("feed clear pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target.view(),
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
                    }));
                    feed.clear_target = false;
                }
                None => {}
            }
        }
    }

    /// Hand consumed clip staging slots back; true when a rendered feed plays clips,
    /// so the frame's one non-blocking poll has map callbacks to fire.
    pub fn after_submit(&mut self) -> bool {
        let mut clips = false;
        for feed in self.feeds.values_mut().filter(|f| f.rendered) {
            if let Some(piece) = feed.playing.as_mut() {
                clips |= piece.plan.after_submit();
            }
        }
        clips
    }

    /// The pipeline GC's list: playing, cued and in-flight cues, or a pass skips on
    /// a cache miss, or a cue builds with a compile on the render thread.
    /// Robustness: a feed nothing plays, cues or reads any more gives its
    /// canvas-sized target back (they used to live for the engine's life, one
    /// per feed name ever used). Runs with the pipeline GC, after plan swaps.
    pub fn gc_targets(&mut self, gpu: &mut GpuContext) {
        let before = self.feeds.len();
        self.feeds.retain(|_, f| {
            let idle = f.playing.is_none() && f.cued.is_none() && f.cueing.is_none() && f.going.is_none() && !f.clear_target;
            // Held by this feed and the GPU context's table only: no plan reads it.
            let unread = f.target.as_ref().is_some_and(|t| Arc::strong_count(t) <= 2);
            !(idle && unread)
        });
        if self.feeds.len() != before {
            log::debug!("feed GC: freed {} idle feed target(s)", before - self.feeds.len());
            self.dirty = true;
        }
        gpu.gc_feed_targets();
    }

    pub fn keep_pipelines(&self, keep: &mut HashSet<String>) {
        for feed in self.feeds.values() {
            for piece in feed.playing.iter().chain(&feed.cued) {
                keep.extend(piece.plan.pipeline_keys().map(String::from));
            }
            if let Some(cue) = &feed.cueing {
                keep.extend(cue.keys.iter().cloned());
            }
        }
    }

    /// An edge-fade bake landed: an edge fade belongs to the surface, so these plans
    /// follow it like the legs do (stale atlas bind groups otherwise).
    pub fn feather_landed(&mut self, gpu: &GpuContext, pack: &LoadedPack, atlas_grew: bool) {
        for feed in self.feeds.values_mut() {
            for piece in feed.playing.iter_mut().chain(&mut feed.cued) {
                piece.plan.feather_landed(gpu, pack, atlas_grew);
            }
        }
    }

    /// The surface textures swapped or grew: re-point every piece's bind groups.
    pub fn surface_landed(&mut self, gpu: &GpuContext) {
        for feed in self.feeds.values_mut() {
            for piece in feed.playing.iter_mut().chain(&mut feed.cued) {
                piece.plan.surface_landed(gpu);
            }
        }
    }

    /// shader-memory P2: the pieces' plans re-key and take landed bakes now
    /// (`Core::finish_bakes`; in a show they do it at their tick).
    pub fn refresh_bakes(&mut self, gpu: &GpuContext) {
        for feed in self.feeds.values_mut() {
            for piece in feed.playing.iter_mut().chain(&mut feed.cued) {
                piece.plan.refresh_bakes(gpu);
            }
        }
    }

    /// Perf GPU-MB inventory: the plans' clips and stills. Targets are counted with
    /// the GPU context, which owns them.
    pub fn gpu_bytes(&self) -> u64 {
        self.feeds
            .values()
            .flat_map(|f| f.playing.iter().chain(&f.cued))
            .map(|p| p.plan.image_gpu_bytes() + p.plan.memory_gpu_bytes())
            .sum()
    }

    /// `feed.get` and the sticky `feeds` channel:
    /// `{ <name>: { playing, cued, reading, layers, overrides } }`. `layers` and
    /// `overrides` are the playing piece's, empty when nothing plays.
    pub fn snapshot(&self) -> Value {
        let feeds: serde_json::Map<String, Value> = self
            .feeds
            .iter()
            .map(|(name, f)| {
                let id = |p: &Option<Piece>| p.as_ref().and_then(|p| p.id.clone());
                let mut overrides = BTreeMap::<String, BTreeMap<String, f32>>::new();
                for (layer, param, value) in f.playing.iter().flat_map(|p| p.knobs.overrides.snapshot()) {
                    overrides.entry(layer).or_default().insert(param, value);
                }
                let layers = f.playing.as_ref().map_or(&[][..], |p| &p.layers);
                let state = json!({
                    "playing": id(&f.playing),
                    "cued": id(&f.cued),
                    "reading": f.reading,
                    "layers": layers,
                    "overrides": overrides,
                });
                (name.clone(), state)
            })
            .collect();
        Value::Object(feeds)
    }
}

impl Feed {
    /// A `go` lands: everything it needs was checked and built when it was accepted,
    /// so this is only pointers. Nobody watching means no fade: an old piece held for
    /// one would come back on screen when the reader does.
    fn land(&mut self, name: &str, go: PendingGo, clock: f64, mode: u32) {
        let seconds = if self.demanded { go.fade_s } else { 0.0 };
        let spec = ClipFadeSpec { seconds, mode: go.mode.unwrap_or(mode) };
        match go.id {
            Some(id) => {
                let cued = self.cued.take_if(|c| c.id.as_deref() == Some(id.as_str()));
                let Some(Piece { mut plan, layers, knobs, .. }) = cued else {
                    // Another cue replaced it while this waited for the bar.
                    log::warn!("feed.go {name:?}: piece {id:?} is no longer cued, keeping what plays");
                    return;
                };
                plan.take_over(self.playing.take().map(Piece::leaving), spec, clock);
                self.playing = Some(Piece { id: Some(id), plan, layers, knobs });
            }
            None => {
                let old = self.playing.take().map(Piece::leaving);
                match go.empty.filter(|_| seconds > 0.0 && old.is_some()) {
                    Some(mut empty) => {
                        empty.take_over(old, spec, clock);
                        self.playing = Some(Piece { id: None, plan: empty, layers: Vec::new(), knobs: Arc::default() });
                    }
                    None => self.clear_target = true,
                }
            }
        }
    }
}

impl Piece {
    /// What [`PassPlan::take_over`] takes: the plan and the overrides it fades out under.
    fn leaving(self) -> (PassPlan, Arc<ParamOverrides>) {
        (self.plan, Arc::clone(&self.knobs.overrides))
    }
}

/// A piece's layers for the `feeds` channel: a scene's layers with each effect's name
/// and declared inputs resolved, so a client can draw their dials without knowing the
/// effect (a piece's inline shaders aren't in any catalog), and no shader source. Also
/// what `param.set` may write: every scalar, plus the fader and mute on a layer (a
/// stage feeds its layer, whose own fader is the one that counts).
fn expand(scene: &SceneFile, raw: &Value, registry: &EffectRegistry) -> Result<(Vec<Value>, Dials)> {
    let mut dials = Dials::new();
    let mut entry = |spec: &LayerSpec, mixer: &[&str]| -> Result<Value> {
        let def = resolve_effect_def(spec, registry)?;
        let scalars = def.inputs.iter().filter(|i| matches!(i, InputSlot::Scalar { .. })).map(InputSlot::name);
        dials.insert(spec.id.clone(), scalars.chain(mixer.iter().copied()).map(String::from).collect());
        let effect = match &spec.effect {
            EffectRef::Named(name) => name.as_str(),
            EffectRef::Inline(_) if def.name.starts_with("inline:") => "inline",
            EffectRef::Inline(_) => def.name.as_str(),
        };
        let inputs: Vec<Value> = def.inputs.iter().map(InputSlot::describe).collect();
        let params = if spec.params.is_null() { json!({}) } else { spec.params.clone() };
        Ok(json!({ "id": spec.id, "effect": effect, "params": params, "inputs": inputs }))
    };
    let mut layers = Vec::with_capacity(scene.layers.len());
    for (i, layer) in scene.layers.iter().enumerate() {
        let mut stages = Vec::with_capacity(layer.stages.len());
        for stage in &layer.stages {
            stages.push(entry(&layer.stage_as_layer(stage), &[LAYER_BYPASS])?);
        }
        let mut out = entry(layer, &[LAYER_OPACITY, LAYER_MUTE, LAYER_BYPASS])?;
        out["select"] = raw[i]["select"].clone();
        out["stages"] = Value::Array(stages);
        layers.push(out);
    }
    Ok((layers, dials))
}

/// Parse a cue and find its effects: everything that can be wrong with a piece short
/// of its shaders and clips. Returns the scene, its user pipeline keys, and the
/// ones the cache doesn't hold with their source.
#[allow(clippy::type_complexity)]
fn prepare(
    cue: &Cue,
    gpu: &GpuContext,
    pack: &LoadedPack,
    registry: &EffectRegistry,
) -> Result<(SceneFile, Vec<String>, Vec<(String, std::sync::Arc<crate::gpu::EffectSource>)>)> {
    let raw = json!({ "version": crate::scene::SCENE_VERSION, "pack": ".", "layers": cue.layers });
    let scene = SceneFile::parse(&raw.to_string())?;
    let (mut keys, mut new) = (Vec::new(), Vec::new());
    for layer in scene.layers_and_stages() {
        resolve_selector(&layer.select, pack).map_err(|e| anyhow::anyhow!("layer {:?}: {e:#}", layer.id))?;
        let def = resolve_effect_def(&layer, registry)?;
        LayerEffect::from_params(def.clone(), &layer.params).map_err(|e| anyhow::anyhow!("layer {:?}: {e:#}", layer.id))?;
        let EffectKind::User { pipeline_key, wgsl, .. } = &def.kind else { continue };
        if keys.contains(pipeline_key) {
            continue;
        }
        keys.push(pipeline_key.clone());
        if !gpu.pipeline_cache.contains_key(pipeline_key) {
            new.push((pipeline_key.clone(), wgsl.clone()));
        }
    }
    Ok((scene, keys, new))
}

/// The render-thread half of a cue: shaders the shadow device prepared, then the plan.
fn build_piece(
    cue: &mut PendingCue,
    gpu: &mut GpuContext,
    pack: &LoadedPack,
    registry: &EffectRegistry,
) -> Result<PassPlan> {
    if let Some(error) = &cue.error {
        anyhow::bail!("{error}");
    }
    for (key, wgsl) in &cue.new {
        if gpu.pipeline_cache.contains_key(key) {
            continue;
        }
        let t0 = Instant::now();
        let pipeline = gpu.compile_user_pipeline(key, wgsl)?;
        gpu.pipeline_cache.insert(key.clone(), pipeline);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        if ms > COLD_COMPILE_WARN_MS {
            log::warn!("pipeline {key} took {ms:.1} ms on the render thread: the precompile missed the shader cache");
        }
    }
    let opened = cue.opening.as_mut().and_then(|o| o.done.take());
    let plan = match opened {
        Some(opened) => PassPlan::build_opened(gpu, pack, &cue.scene, registry, &cue.dir, opened)?,
        None => PassPlan::build(gpu, pack, &cue.scene, registry, &cue.dir, Carry::Fresh)?,
    };
    let plan = over_transparent(plan);
    // Drawing into your own target is a device-fatal validation error.
    if plan.reads_a_feed() {
        anyhow::bail!("a piece can't read a feed: its layers render into one");
    }
    Ok(plan)
}

/// A feed's plan draws over transparent: the plan default is opaque black.
fn over_transparent(mut plan: PassPlan) -> PassPlan {
    plan.clear_color = wgpu::Color::TRANSPARENT;
    plan
}

fn empty_plan(gpu: &mut GpuContext, pack: &LoadedPack, registry: &EffectRegistry) -> Result<PassPlan> {
    let scene = SceneFile::parse(&json!({ "version": crate::scene::SCENE_VERSION, "pack": ".", "layers": [] }).to_string())?;
    Ok(over_transparent(PassPlan::build(gpu, pack, &scene, registry, Path::new("."), Carry::Fresh)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Core, Quantize};
    use crate::rpc::{self, Actor, Command, EngineCommand};
    use crate::Cli;

    const W: u32 = 64;
    const H: u32 = 32;
    const RED: [u8; 4] = [255, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];

    /// A 64×32 pack (`left`, `right`: hard halves of the top two thirds, so the bottom
    /// row is lit by no region) and stills, in a fresh temp dir.
    fn fixture(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("wzrd-feeds-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let pack = dir.join("pack");
        std::fs::create_dir_all(&pack).unwrap();
        let mask = |name: &str, f: &dyn Fn(u32, u32) -> bool| {
            image::GrayImage::from_fn(W, H, |x, y| image::Luma([if f(x, y) { 255 } else { 0 }]))
                .save(pack.join(format!("{name}.png")))
                .unwrap();
        };
        mask("left", &|x, y| x < W / 2 && y < 24);
        mask("right", &|x, y| x >= W / 2 && y < 24);
        std::fs::write(
            pack.join("pack.json"),
            r#"{"version":1,"projector_resolution":[64,32],"regions":[
                {"id":"left","mask":"left.png"},{"id":"right","mask":"right.png"}]}"#,
        )
        .unwrap();
        for (name, c) in [("red", RED), ("blue", BLUE)] {
            image::RgbaImage::from_pixel(8, 8, image::Rgba(c)).save(dir.join(format!("{name}.png"))).unwrap();
        }
        image::RgbaImage::from_fn(32, 16, |x, y| image::Rgba([(x * 8) as u8, (y * 16) as u8, 90, 255]))
            .save(dir.join("ramp.png"))
            .unwrap();
        dir
    }

    fn reader() -> Value {
        json!({ "id": "feed_crowd", "select": { "all": true, "merge": true }, "effect": "videoClip",
                "params": { "image": { "feed": "crowd" } } })
    }

    fn still(id: &str, region: &str, file: &str) -> Value {
        json!({ "id": id, "select": { "region": region }, "effect": "videoClip",
                "params": { "image": { "clip": file, "placement": "canvas", "fit": "stretch" } } })
    }

    fn scene_json(layers: Value) -> String {
        json!({ "version": 1, "pack": "pack", "transport": { "bpm": 400 }, "layers": layers }).to_string()
    }

    /// A windowless two-leg engine, driven as a host and the RPC surface do.
    struct Rig {
        core: Core,
        dir: PathBuf,
    }

    impl Rig {
        fn new(tag: &str, layers: Value) -> Option<Self> {
            let dir = fixture(tag);
            let scene = dir.join("scene.json");
            std::fs::write(&scene, scene_json(layers)).unwrap();
            let cli = Cli {
                pack: None,
                scene,
                effects: None,
                display: None,
                windowed: false,
                no_osc: true,
                osc_addr: "127.0.0.1:9000".parse().unwrap(),
                ws_addr: None,
                frame_cap_hz: 0,
                perf: Default::default(),
                gpu_timing: 0,
            };
            let mut core = Core::with_topology(&cli, true).unwrap();
            if core.init_gpu_offscreen(W, H, None).is_err() {
                eprintln!("no adapter — skipping");
                return None;
            }
            Some(Self { core, dir })
        }

        fn frames(&mut self, n: usize) {
            for _ in 0..n {
                self.core.poll_inbound();
                self.core.redraw().unwrap();
            }
        }

        /// Send a command and run frames until its reply lands.
        fn call(&mut self, make: impl FnOnce(Sender<Result<Value, String>>) -> Command) -> Result<Value, String> {
            let (tx, rx) = crossbeam_channel::bounded(1);
            rpc::handle(&mut self.core, EngineCommand::new(make(tx)));
            for _ in 0..2000 {
                if let Ok(reply) = rx.try_recv() {
                    return reply;
                }
                self.frames(1);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            panic!("no reply");
        }

        fn cue(&mut self, id: &str, layers: Value) -> Result<Value, String> {
            let cue = Cue { name: "crowd".into(), id: id.into(), dir: self.dir.clone(), layers };
            self.call(|reply| Command::FeedCue { cue, reply })
        }

        fn go(&mut self, id: Value, fade_s: f32, quantize: &str) -> Result<Value, String> {
            let go = Go { name: "crowd".into(), id, fade_s: Some(fade_s), mode: None, quantize: Some(quantize.into()) };
            self.call(|reply| Command::FeedGo { go, reply })
        }

        /// What the feed is doing, without the playing piece's layers.
        fn state(&self) -> Value {
            let mut state = self.core.feed_parts().0.snapshot()["crowd"].clone();
            let object = state.as_object_mut().expect("the feed exists");
            object.remove("layers");
            object.remove("overrides");
            state
        }

        /// `param.set {feed, ...}` as a client sends it.
        fn knob(&self, layer: &str, param: &str, value: Value) -> Result<Value, String> {
            knob_on(&self.core, "crowd", layer, param, value)
        }

        fn scene_load(&mut self, layers: Value) {
            let json = scene_json(layers);
            self.call(|reply| Command::SceneLoad { json, base_rev: None, actor: Actor::Ui, reply }).unwrap();
        }

        fn set(&self, layer: &str, param: &str, value: f32) {
            let (ctx, _) = self.core.control_channel();
            ctx.overrides.set(layer, param, value);
        }

        /// The live composite's light as last rendered, `[r, g, b]` per pixel.
        fn wall(&self) -> Vec<[f32; 3]> {
            let gpu = self.core.feed_parts().1;
            read_rgb(gpu, &gpu.composite_texture)
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn knob_on(core: &Core, feed: &str, layer: &str, param: &str, value: Value) -> Result<Value, String> {
        let (ctx, tx) = core.control_channel();
        let req = rpc::JsonRpcRequest {
            jsonrpc: None,
            id: None,
            method: "param.set".into(),
            params: json!({ "feed": feed, "layer": layer, "param": param, "value": value }),
        };
        rpc::dispatch(&ctx, &tx, &req, &mut Actor::Ui).map_err(|e| e.message)
    }

    fn read_rgb(gpu: &GpuContext, texture: &wgpu::Texture) -> Vec<[f32; 3]> {
        let row = W * 8;
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("feed test readback"),
            size: (row * H) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) },
            },
            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        );
        gpu.queue.submit(Some(enc.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let bytes = buf.slice(..).get_mapped_range().expect("buffer is mapped").to_vec();
        rgb_of_rgba16f(&bytes)
    }

    fn rgb_of_rgba16f(bytes: &[u8]) -> Vec<[f32; 3]> {
        let half = |b: &[u8]| crate::telemetry::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        bytes.chunks_exact(8).map(|t| [half(&t[0..2]), half(&t[2..4]), half(&t[4..6])]).collect()
    }

    fn at(wall: &[[f32; 3]], x: u32, y: u32) -> [f32; 3] {
        wall[(y * W + x) as usize]
    }

    fn lit(p: [f32; 3]) -> bool {
        p.iter().any(|c| *c > 0.05)
    }

    fn dark(wall: &[[f32; 3]]) -> bool {
        wall.iter().all(|p| !lit(*p))
    }

    /// D7's central claim: a piece through a reader is the picture the same layers
    /// make drawn directly: overlap, overdrive and masks included, because a feed's
    /// layers draw with their own masks through an ordinary plan. Run for the plain
    /// reader and for the feed on stage 0 of a chain (how a stack of effects sits on
    /// a whole piece). Hard masks: a feathered union edge reads mask², accepted.
    #[test]
    fn a_reader_matches_the_same_layers_drawn_directly() {
        let dir = fixture("direct");
        let pack = LoadedPack::load(&dir.join("pack")).unwrap();
        let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(W, H, None, &pack, false, false)) else {
            eprintln!("no adapter — skipping");
            return;
        };
        let registry = EffectRegistry::new(None);
        let scene = |layers: Value| {
            SceneFile::parse(&json!({ "version": 1, "pack": ".", "layers": layers }).to_string()).unwrap()
        };
        let mut hot = still("hot", "right", "ramp.png");
        hot["params"]["gain"] = json!(2.0);
        let mut over = still("over", "left", "blue.png");
        over["params"]["gain"] = json!(0.5);
        let piece = scene(json!([still("base", "left", "ramp.png"), over, hot]));

        let (audio, sliders, overrides) =
            (crate::osc::AudioFeatures::new(), crate::drivers::SliderBank::new(), ParamOverrides::default());
        let ctx = FrameContext {
            elapsed_sec: 0.5,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &audio,
            sliders: &sliders,
            audio_listen: 1.0,
        };

        let mut direct = PassPlan::build(&mut gpu, &pack, &piece, &registry, &dir, Carry::Fresh).unwrap();
        direct.tick(&gpu, &ctx, &overrides, true);
        let want = rgb_of_rgba16f(&crate::compositor::tests::render_composite(&gpu, &direct));
        assert!(want.iter().any(|p| p[0] > 1.0), "not vacuous: the piece overdrives past 1");
        assert!(lit(at(&want, 10, 10)) && lit(at(&want, 50, 10)));
        assert!(!lit(at(&want, 10, 28)), "not vacuous: the bottom of the canvas is outside every mask");

        let mut plan = over_transparent(PassPlan::build(&mut gpu, &pack, &piece, &registry, &dir, Carry::Fresh).unwrap());
        plan.tick(&gpu, &ctx, &overrides, true);
        let target = gpu.feed_target("crowd");
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        plan.encode_uploads(&gpu, &mut enc);
        plan.encode_composite(&gpu, &mut enc, target.lock().unwrap().view(), None);
        gpu.queue.submit(Some(enc.finish()));

        let chained = json!({ "id": "r", "select": { "all": true, "merge": true }, "effect": "videoClip",
            "stages": [{ "id": "src", "effect": "videoClip", "params": { "image": { "feed": "crowd" } } }] });
        for read in [reader(), chained] {
            let mut r = PassPlan::build(&mut gpu, &pack, &scene(json!([read])), &registry, &dir, Carry::Fresh).unwrap();
            assert!(r.warnings.is_empty(), "{:?}", r.warnings);
            r.tick(&gpu, &ctx, &overrides, true);
            let got = rgb_of_rgba16f(&crate::compositor::tests::render_composite(&gpu, &r));
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                for c in 0..3 {
                    assert!((a[c] - b[c]).abs() < 2e-3, "pixel {i} channel {c}: reader {a:?}, direct {b:?}");
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A saved scene boots before anything has cued: the reader reads transparent,
    /// a plan with no warnings, and the channel can say who's reading.
    #[test]
    fn a_reader_with_no_feed_draws_nothing_and_warns_nothing() {
        let Some(mut rig) = Rig::new("nofeed", json!([reader()])) else { return };
        rig.frames(3);
        let (ctx, _) = rig.core.control_channel();
        let (id, rx) = ctx.bus.subscribe(["hot_reload".to_string()].into_iter().collect());
        rig.scene_load(json!([reader()]));
        let reply = rx.try_iter().filter(|f| f.channel == "hot_reload").last().expect("the apply reports");
        ctx.bus.unsubscribe(id);
        assert!(reply.payload["message"].is_null(), "no warning: {}", reply.payload);
        rig.frames(2);
        assert!(dark(&rig.wall()));
        assert_eq!(rig.state(), json!({ "playing": null, "cued": null, "reading": true }));
    }

    /// The whole loop on rendered pixels: nothing on the wall while cued, the piece
    /// on `go`, the next piece on the next `go`, and a KILL that goes dark at once
    /// rather than freezing the last frame.
    #[test]
    fn cue_go_and_kill_show_on_the_wall() {
        let Some(mut rig) = Rig::new("loop", json!([reader()])) else { return };
        rig.frames(2);
        let reply = rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();
        assert_eq!(reply["warnings"], json!([]));
        rig.frames(2);
        assert!(dark(&rig.wall()), "cued is not on the wall");
        assert_eq!(rig.state(), json!({ "playing": null, "cued": "a", "reading": true }));

        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        assert_eq!(rig.state(), json!({ "playing": "a", "cued": null, "reading": true }));
        let wall = rig.wall();
        assert!(at(&wall, 10, 10)[0] > 0.9, "the piece lights its region: {:?}", at(&wall, 10, 10));
        assert!(!lit(at(&wall, 50, 10)), "and only that one");

        rig.cue("b", json!([still("x", "right", "blue.png")])).unwrap();
        rig.go(json!("b"), 0.0, "now").unwrap();
        rig.frames(2);
        let wall = rig.wall();
        assert!(!lit(at(&wall, 10, 10)) && at(&wall, 50, 10)[2] > 0.9, "a cut swaps pieces");

        rig.go(Value::Null, 0.0, "now").unwrap();
        rig.frames(1);
        assert!(dark(&rig.wall()), "KILL must not freeze the last frame");
        assert_eq!(rig.state(), json!({ "playing": null, "cued": null, "reading": true }));
    }

    /// `reading` is the live reader's fader: down, the feed neither renders nor
    /// counts as watched, a KILL still clears the target, and a `go` it can't show
    /// cuts instead of holding the old piece for a fade nobody sees.
    #[test]
    fn a_muted_reader_costs_nothing_and_stops_reading() {
        let Some(mut rig) = Rig::new("muted", json!([reader()])) else { return };
        rig.frames(2);
        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        assert!(lit(at(&rig.wall(), 10, 10)));

        rig.set("feed_crowd", "@opacity", 0.0);
        rig.frames(2);
        assert_eq!(rig.state()["reading"], json!(false));
        let feed = &rig.core.feed_parts().0.feeds["crowd"];
        assert!(!feed.rendered && !feed.demanded, "no reader drawing, no render");

        let one = rig.core.feed_parts().0.gpu_bytes();
        rig.cue("b", json!([still("x", "right", "blue.png")])).unwrap();
        rig.go(json!("b"), 30.0, "now").unwrap();
        rig.frames(1);
        assert_eq!(rig.core.feed_parts().0.gpu_bytes(), one, "the old piece didn't stay for a fade nobody sees");
        rig.go(Value::Null, 0.0, "now").unwrap();
        rig.frames(1);

        rig.set("feed_crowd", "@opacity", 1.0);
        rig.frames(2);
        assert_eq!(rig.state()["reading"], json!(true));
        assert!(dark(&rig.wall()), "cleared while nobody watched: nothing old comes back");
    }

    /// A TAKE doesn't touch the feed: same plan, same stream, and the playhead just
    /// keeps going. Both legs read the one target, so the piece stays on the wall
    /// whichever leg is up, and a look without a reader takes it off.
    #[test]
    fn a_take_leaves_the_feeds_plan_and_playheads_alone() {
        let Some(mut rig) = Rig::new("take", json!([reader()])) else { return };
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hap_long.mov");
        let piece = json!([{ "id": "c", "select": { "region": "left" }, "effect": "videoClip",
            "params": { "image": { "clip": clip, "placement": "canvas", "fit": "stretch" } } }]);
        rig.frames(2);
        rig.cue("a", piece).unwrap();
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(5);

        let source = |rig: &Rig| rig.core.feed_parts().0.feeds["crowd"].playing.as_ref().unwrap().plan.first_clip();
        let before = source(&rig);

        // A different look: another effect on the reader, plus a layer of the operator's own.
        rig.core.control_channel().0.clip_fade.set_seconds(0.0);
        let mut with_fx = reader();
        with_fx["effect"] = json!("videoClip");
        with_fx["params"]["gain"] = json!(0.5);
        rig.scene_load(json!([with_fx, still("own", "right", "blue.png")]));
        rig.call(|reply| Command::Promote { fade_ms: 0.0, quantize: Quantize::Now, reply }).unwrap();
        rig.frames(3);
        let after = source(&rig);
        assert!(Arc::ptr_eq(&before.0, &after.0), "same stream: the plan was not rebuilt");
        assert!(lit(at(&rig.wall(), 50, 10)), "the look is live: {:?}", at(&rig.wall(), 50, 10));
        assert!(lit(at(&rig.wall(), 10, 10)), "and the piece is still on it");
        assert_eq!(rig.state()["reading"], json!(true));
        // Neither reopened nor restarted. The legs share a wall clock here, so the
        // clock copy at the swap moves it by a blink at most, in either direction.
        let moved = (after.1 - before.1 + 1.0).rem_euclid(2.0) - 1.0;
        assert!(moved.abs() < 0.5, "the playhead kept its place: moved {moved}");

        rig.scene_load(json!([still("own", "right", "blue.png")]));
        rig.call(|reply| Command::Promote { fade_ms: 0.0, quantize: Quantize::Now, reply }).unwrap();
        rig.frames(3);
        assert_eq!(rig.state()["reading"], json!(false), "a look with no reader takes it off the wall");
        assert_eq!(rig.state()["playing"], json!("a"), "and holds it");
        assert!(!lit(at(&rig.wall(), 10, 10)));
    }

    /// A plan is built long before its turn, at clock 0. `go` starts its clips at
    /// their in point however late it comes and wherever the transport has got to.
    #[test]
    fn a_clip_cued_early_starts_at_its_in_point_at_go() {
        let Some(mut rig) = Rig::new("inpoint", json!([reader()])) else { return };
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hap_long.mov"); // 2 s
        let piece = json!([{ "id": "c", "select": { "region": "left" }, "effect": "videoClip",
            "params": { "image": { "clip": clip, "in": 0.5, "out": 1.0, "placement": "canvas", "fit": "stretch" } } }]);
        rig.cue("a", piece).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1300));
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(1);
        let (clock, playhead) = {
            let plan = &rig.core.feed_parts().0.feeds["crowd"].playing.as_ref().unwrap().plan;
            (plan.clip_clock(), plan.first_clip().1)
        };
        assert!(clock > 1.3, "not vacuous: the transport has moved on, clock {clock}");
        // A frame or so after landing: the in point of a 2 s clip trimmed to 0.5..1.
        assert!((1.0..1.2).contains(&playhead), "playhead {playhead}");
        rig.frames(3);
        assert!(lit(at(&rig.wall(), 10, 10)), "and it shows from there");
    }

    /// A piece starts when it starts to show. Under a black dip that is 60% into the
    /// fade: until then its clips hold their in point and `time` reads 0, so none of
    /// its opening plays behind the black.
    #[test]
    fn a_black_dip_starts_the_new_piece_when_it_shows() {
        let Some(mut rig) = Rig::new("dipstart", json!([reader()])) else { return };
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hap_long.mov"); // 2 s
        rig.frames(2);
        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        let piece = json!([{ "id": "c", "select": { "region": "right" }, "effect": "videoClip",
            "params": { "image": { "clip": clip, "placement": "canvas", "fit": "stretch" } } }]);
        rig.cue("b", piece).unwrap();
        let go = Go { name: "crowd".into(), id: json!("b"), fade_s: Some(1.0), mode: Some("black".into()), quantize: Some("now".into()) };
        rig.call(|reply| Command::FeedGo { go, reply }).unwrap();
        let t0 = Instant::now();
        let read = |rig: &Rig| {
            let plan = &rig.core.feed_parts().0.feeds["crowd"].playing.as_ref().unwrap().plan;
            (plan.first_clip().1, plan.piece_time())
        };
        rig.frames(3);
        let (playhead, (time, held)) = read(&rig);
        if t0.elapsed().as_secs_f32() < 0.5 {
            assert!(held && playhead == 0.0 && time == 0.0, "held at its start: {playhead} {time} {held}");
        }
        let released = loop {
            rig.frames(1);
            let (playhead, (time, held)) = read(&rig);
            if !held {
                break (t0.elapsed().as_secs_f32(), playhead, time);
            }
            assert!(t0.elapsed().as_secs_f32() < 5.0, "never released");
        };
        let (at_s, playhead, time) = released;
        assert!(at_s >= 0.6, "not before the black has passed: {at_s}");
        assert!(playhead < 0.1 && time < 0.1, "from the very start: playhead {playhead}, time {time}");
        std::thread::sleep(std::time::Duration::from_millis(300));
        rig.frames(2);
        let (playhead, (time, _)) = read(&rig);
        assert!(playhead > 0.2 && (playhead - time).abs() < 0.05, "and both run together: {playhead} {time}");
    }

    /// The GC keeps what a feed draws with: a cued piece's shader survives it, while
    /// a shader nobody references any more goes; miss one and its pass silently draws
    /// nothing. Pinned on the rendered pixel.
    #[test]
    fn a_cued_pieces_shaders_survive_a_gc() {
        let Some(mut rig) = Rig::new("gc", json!([reader()])) else { return };
        let shader = |r: f32| {
            json!({ "inline": true,
                "wgsl": format!("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>({r:.3}, 0.0, 0.0, 1.0) * mask; }}\n") })
        };
        let layers = |r: f32| json!([{ "id": "s", "select": { "region": "left" }, "effect": shader(r) }]);
        let keys = |rig: &Rig| rig.core.feed_parts().1.pipeline_cache.keys().filter(|k| k.starts_with("inline:")).count();
        rig.frames(2);

        rig.cue("a", layers(0.9)).unwrap();
        rig.core.gc_pipelines();
        assert_eq!(keys(&rig), 1, "cued: kept");
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        rig.core.gc_pipelines();
        assert_eq!(keys(&rig), 1, "playing: kept");
        rig.frames(1);
        assert!(at(&rig.wall(), 10, 10)[0] > 0.5, "the pass still finds its pipeline");

        rig.cue("b", layers(0.5)).unwrap();
        rig.core.gc_pipelines();
        assert_eq!(keys(&rig), 2, "playing + cued");
        rig.go(json!("b"), 0.0, "now").unwrap();
        rig.frames(2);
        rig.core.gc_pipelines();
        assert_eq!(keys(&rig), 1, "not a leak: a replaced piece's shader goes");
    }

    /// `quantize: "bar"` waits for the next bar on live's clock, a newer go replaces
    /// a pending one, and a KILL overtakes it.
    #[test]
    fn go_lands_on_the_next_bar() {
        // 400 bpm: a bar is 0.6 s.
        let Some(mut rig) = Rig::new("bar", json!([reader()])) else { return };
        rig.frames(2);
        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();
        assert_eq!(rig.go(json!("a"), 0.0, "bar").unwrap()["state"], json!("pending"));
        assert_eq!(rig.state()["playing"], json!(null), "not before the bar");
        let t0 = Instant::now();
        while rig.state()["playing"].is_null() {
            assert!(t0.elapsed().as_secs_f32() < 1.0, "a bar came and went");
            rig.frames(1);
        }
        assert_eq!(rig.state()["playing"], json!("a"));

        rig.cue("b", json!([still("x", "right", "blue.png")])).unwrap();
        rig.go(json!("b"), 0.0, "bar").unwrap();
        rig.go(Value::Null, 0.0, "now").unwrap();
        rig.frames(1);
        assert!(dark(&rig.wall()), "KILL replaces the go that was waiting");
        std::thread::sleep(std::time::Duration::from_millis(700));
        rig.frames(2);
        assert!(dark(&rig.wall()), "and it never lands");
        assert_eq!(rig.state()["cued"], json!("b"), "the cue is still there for a new Start");
    }

    /// A turn change: the old piece retires inside the target and the new one enters
    /// over it, so both hold memory during the fade and the old one is gone after.
    /// A clear with a fade runs the same path down to dark and then clears.
    #[test]
    fn a_go_with_a_fade_crossfades_inside_the_target() {
        let Some(mut rig) = Rig::new("fade", json!([reader()])) else { return };
        rig.frames(2);
        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        let one = rig.core.feed_parts().0.gpu_bytes();
        assert!(one > 0);

        rig.cue("b", json!([still("x", "right", "blue.png")])).unwrap();
        rig.go(json!("b"), 0.4, "now").unwrap();
        let t0 = Instant::now();
        rig.frames(2);
        let bytes = rig.core.feed_parts().0.gpu_bytes();
        assert_eq!(bytes, 2 * one, "both pieces run during the fade");
        std::thread::sleep(std::time::Duration::from_millis(200));
        rig.frames(2);
        if t0.elapsed().as_secs_f32() < 0.35 {
            let wall = rig.wall();
            assert!(lit(at(&wall, 10, 10)) && lit(at(&wall, 50, 10)), "mid-fade both show");
            assert!(at(&wall, 10, 10)[0] < 0.95 && at(&wall, 50, 10)[2] < 0.95, "neither at full: {wall:?}");
        }
        std::thread::sleep(std::time::Duration::from_millis(300));
        rig.frames(2);
        assert_eq!(rig.core.feed_parts().0.gpu_bytes(), one, "the old plan is gone after");
        let wall = rig.wall();
        assert!(!lit(at(&wall, 10, 10)) && at(&wall, 50, 10)[2] > 0.9);

        rig.go(Value::Null, 0.2, "now").unwrap();
        rig.frames(2);
        assert_eq!(rig.state()["playing"], json!(null), "cleared at once as far as anyone asks");
        std::thread::sleep(std::time::Duration::from_millis(300));
        rig.frames(2);
        assert_eq!(rig.core.feed_parts().0.gpu_bytes(), 0);
        assert!(dark(&rig.wall()));
    }

    /// `mode: "black"` dips through black: early on the old piece dims and the new
    /// one hasn't started. An unknown mode is refused.
    #[test]
    fn a_go_in_black_mode_dips_through_black() {
        let Some(mut rig) = Rig::new("dip", json!([reader()])) else { return };
        rig.frames(2);
        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        rig.cue("b", json!([still("x", "right", "blue.png")])).unwrap();
        let go = |mode: &str| Go {
            name: "crowd".into(), id: json!("b"), fade_s: Some(1.0), mode: Some(mode.into()), quantize: Some("now".into()),
        };
        let refused = rig.call(|reply| Command::FeedGo { go: go("wipe"), reply });
        assert!(refused.is_err_and(|e| e.contains("unknown mode")));
        rig.call(|reply| Command::FeedGo { go: go("black"), reply }).unwrap();
        let t0 = Instant::now();
        rig.frames(2);
        std::thread::sleep(std::time::Duration::from_millis(150));
        rig.frames(2);
        if t0.elapsed().as_secs_f32() < 0.4 {
            let wall = rig.wall();
            let old = at(&wall, 10, 10)[0];
            assert!(old > 0.05 && old < 0.95, "the old piece dims first: {old}");
            assert!(!lit(at(&wall, 50, 10)), "the new one waits for black: {:?}", at(&wall, 50, 10));
        }
        std::thread::sleep(std::time::Duration::from_millis(1000));
        rig.frames(2);
        let wall = rig.wall();
        assert!(!lit(at(&wall, 10, 10)) && at(&wall, 50, 10)[2] > 0.9);
    }

    /// A second go during a piece's fade-in: it leaves from the level it reached, not
    /// back at full. One held at the gate (still at level 0) just never shows.
    #[test]
    fn a_piece_caught_fading_in_leaves_from_where_it_got() {
        let Some(mut rig) = Rig::new("midfade", json!([reader()])) else { return };
        rig.frames(2);
        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();
        rig.go(json!("a"), 1000.0, "now").unwrap();
        rig.frames(3);
        let level = at(&rig.wall(), 10, 10)[0];
        assert!(level < 0.05, "barely in: {level}");
        rig.cue("b", json!([still("x", "right", "blue.png")])).unwrap();
        rig.go(json!("b"), 1000.0, "now").unwrap();
        rig.frames(3);
        let now = at(&rig.wall(), 10, 10)[0];
        assert!(now < 0.05, "no pop back to full: {now}");
    }

    /// What must be refused, and that a refusal changes nothing. A piece reading a
    /// feed would be device-fatal: the target would be drawn to and sampled at once.
    #[test]
    fn a_bad_cue_or_go_is_refused_and_changes_nothing() {
        let Some(mut rig) = Rig::new("bad", json!([reader()])) else { return };
        rig.frames(2);
        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();

        let bad_wgsl = json!({ "inline": true, "wgsl": "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return nope; }\n" });
        for (id, layers) in [
            ("no-region", json!([still("x", "nope", "red.png")])),
            ("no-effect", json!([{ "id": "x", "select": { "all": true }, "effect": "nope" }])),
            ("dup", json!([still("x", "left", "red.png"), still("x", "right", "red.png")])),
            ("not-layers", json!({ "layers": [] })),
            ("bad-shader", json!([{ "id": "x", "select": { "all": true }, "effect": bad_wgsl }])),
            ("self", json!([reader()])),
        ] {
            let e = rig.cue(id, layers).unwrap_err();
            assert!(e.contains(id), "the error names the piece: {e}");
        }
        assert_eq!(rig.state()["cued"], json!("a"), "the good cue is untouched");
        rig.frames(2);

        // A missing clip is a warning, not an error: the caller decides, and the rest plays.
        let missing = rig.cue("gone", json!([still("x", "left", "nowhere.mov")])).unwrap();
        assert_eq!(missing["warnings"].as_array().unwrap().len(), 1, "{missing}");
        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();

        assert!(rig.go(json!("b"), 0.0, "now").unwrap_err().contains("no cued piece"));
        assert!(rig.go(json!(3), 0.0, "now").is_err());
        assert!(rig.go(json!("a"), 0.0, "sometime").is_err());
        assert!(rig.go(json!("a"), -1.0, "now").is_err());
        let forgot_id = serde_json::from_value::<Go>(json!({ "name": "crowd" }));
        assert!(forgot_id.is_err(), "a go that forgets its id is not a KILL");
        rig.frames(2);
        assert_eq!(rig.state(), json!({ "playing": null, "cued": "a", "reading": true }));

        // A retried go: what it asked for already happened.
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(1);
        assert_eq!(rig.go(json!("a"), 0.0, "now").unwrap()["state"], json!("playing"));
    }

    /// A newer cue supersedes one still compiling and tells its caller, and the design
    /// leg's own pending apply is a different slot: neither drops the other.
    #[test]
    fn a_cue_has_its_own_pending_slot() {
        let Some(mut rig) = Rig::new("slot", json!([reader()])) else { return };
        rig.frames(2);
        let shader = |r: f32| {
            json!({ "inline": true,
                "wgsl": format!("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>({r:.3}, 0.0, 0.0, 1.0) * mask; }}\n") })
        };
        let layers = |r: f32| json!([{ "id": "s", "select": { "region": "left" }, "effect": shader(r) }]);

        let (old_tx, old_rx) = crossbeam_channel::bounded(1);
        let cue = Cue { name: "crowd".into(), id: "old".into(), dir: rig.dir.clone(), layers: layers(0.25) };
        rpc::handle(&mut rig.core, EngineCommand::new(Command::FeedCue { cue, reply: old_tx }));

        // A design edit bringing its own new shader arrives while the cue compiles.
        let (edit_tx, edit_rx) = crossbeam_channel::bounded(1);
        let json = scene_json(json!([reader(), { "id": "own", "select": { "region": "right" }, "effect": shader(0.75) }]));
        rpc::handle(&mut rig.core, EngineCommand::new(Command::SceneLoad { json, base_rev: None, actor: Actor::Ui, reply: edit_tx }));

        assert!(rig.cue("new", layers(0.5)).is_ok());
        let superseded = old_rx.try_recv().expect("the older cue was answered").unwrap_err();
        assert!(superseded.contains("superseded"), "{superseded}");
        assert_eq!(rig.state()["cued"], json!("new"));

        let t0 = Instant::now();
        let edit = loop {
            if let Ok(reply) = edit_rx.try_recv() {
                break reply;
            }
            assert!(t0.elapsed().as_secs_f32() < 10.0, "the design apply never finished");
            rig.frames(1);
        };
        assert!(edit.is_ok(), "{edit:?}");
        assert_eq!(rig.state()["cued"], json!("new"), "the design edit left the cue alone");
    }

    /// The sticky channel's first word and its wire shape.
    #[test]
    fn the_channel_says_what_each_feed_is_doing() {
        let Some(mut rig) = Rig::new("channel", json!([])) else { return };
        rig.frames(1);
        let (ctx, _) = rig.core.control_channel();
        let (id, rx) = ctx.bus.subscribe(["feeds".to_string()].into_iter().collect());
        assert_eq!(rx.try_recv().expect("sticky: replayed on subscribe").payload, json!({}));

        rig.cue("a", json!([still("x", "left", "red.png")])).unwrap();
        rig.frames(1);
        let last = rx.try_iter().last().expect("a cue emits");
        assert_eq!(last.channel, "feeds");
        assert_eq!(
            last.payload,
            json!({ "crowd": { "playing": null, "cued": "a", "reading": false, "layers": [], "overrides": {} } })
        );

        rig.frames(5);
        assert!(rx.try_recv().is_err(), "nothing changed, nothing emitted");
        ctx.bus.unsubscribe(id);
    }

    /// Two layers on two regions, one with a dial not at its default. Red left, blue right.
    fn two_layers() -> Value {
        let mut hot = still("hot", "left", "red.png");
        hot["params"]["gain"] = json!(0.8);
        json!([hot, still("cool", "right", "blue.png")])
    }

    /// A dial, fader and mute reach one layer of a playing piece, on rendered pixels:
    /// the other layer doesn't move, the leg's own tables aren't touched, a TAKE
    /// doesn't reset them, and the next `go` starts clean.
    #[test]
    fn a_knob_inside_a_piece_moves_one_layer_and_ends_with_the_piece() {
        let Some(mut rig) = Rig::new("knob", json!([reader()])) else { return };
        rig.frames(2);
        rig.cue("a", two_layers()).unwrap();
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        let before = rig.wall();
        let (l0, r0) = (at(&before, 10, 10)[0], at(&before, 50, 10)[2]);
        assert!((l0 - 0.8).abs() < 0.02 && r0 > 0.9, "left {l0}, right {r0}");

        rig.knob("hot", "gain", json!(0.4)).unwrap();
        rig.frames(2);
        let wall = rig.wall();
        assert!((at(&wall, 10, 10)[0] - 0.4).abs() < 0.02, "the dial: {:?}", at(&wall, 10, 10));
        assert_eq!(at(&wall, 50, 10), at(&before, 50, 10), "the other layer didn't move");

        rig.knob("hot", "@opacity", json!(0.5)).unwrap();
        rig.frames(2);
        let wall = rig.wall();
        assert!((at(&wall, 10, 10)[0] - 0.2).abs() < 0.02, "the fader: {:?}", at(&wall, 10, 10));

        rig.knob("hot", "@mute", json!(1.0)).unwrap();
        rig.frames(2);
        let wall = rig.wall();
        assert!(!lit(at(&wall, 10, 10)), "the mute");
        assert_eq!(at(&wall, 50, 10), at(&before, 50, 10), "still only that layer");
        rig.knob("hot", "@mute", Value::Null).unwrap();

        // Neither leg holds any of it.
        let (ctx, _) = rig.core.control_channel();
        assert!(ctx.overrides.snapshot().is_empty() && ctx.design_overrides.snapshot().is_empty());

        // A TAKE of another look on the reader: the piece keeps its knobs.
        rig.core.control_channel().0.clip_fade.set_seconds(0.0);
        let mut with_fx = reader();
        with_fx["params"]["gain"] = json!(1.0);
        rig.scene_load(json!([with_fx, still("own", "right", "red.png")]));
        rig.call(|reply| Command::Promote { fade_ms: 0.0, quantize: Quantize::Now, reply }).unwrap();
        rig.frames(3);
        let wall = rig.wall();
        assert!((at(&wall, 10, 10)[0] - 0.2).abs() < 0.02, "after a TAKE: {:?}", at(&wall, 10, 10));
        assert_eq!(rig.state()["playing"], json!("a"));
        rig.scene_load(json!([reader()]));
        rig.call(|reply| Command::Promote { fade_ms: 0.0, quantize: Quantize::Now, reply }).unwrap();

        // Null lets go of one; the other stays.
        rig.knob("hot", "gain", Value::Null).unwrap();
        rig.frames(2);
        assert!((at(&rig.wall(), 10, 10)[0] - 0.4).abs() < 0.02, "the scene's 0.8 under the fader's 0.5");

        // The same piece again is a new turn: full level, whatever was set.
        rig.cue("a", two_layers()).unwrap();
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        assert_eq!(at(&rig.wall(), 10, 10), at(&before, 10, 10), "a new go starts clean");
        assert_eq!(rig.core.feed_parts().0.snapshot()["crowd"]["overrides"], json!({}));
    }

    /// A piece fading out keeps what the operator did to it: its muted layer doesn't
    /// come back for the fade. And the next piece owes it nothing, even a layer with
    /// the same id.
    #[test]
    fn a_leaving_piece_keeps_its_knobs_and_the_next_one_owes_it_nothing() {
        let Some(mut rig) = Rig::new("leaving", json!([reader()])) else { return };
        rig.frames(2);
        rig.cue("a", two_layers()).unwrap();
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        rig.knob("hot", "@mute", json!(1.0)).unwrap();
        rig.frames(2);
        assert!(!lit(at(&rig.wall(), 10, 10)));

        // `hot` again, on the other region.
        rig.cue("b", json!([still("hot", "right", "blue.png")])).unwrap();
        rig.go(json!("b"), 0.3, "now").unwrap();
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f32() < 0.2 {
            rig.frames(1);
            assert!(!lit(at(&rig.wall(), 10, 10)), "the muted layer stays down through the fade");
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
        rig.frames(2);
        assert!(at(&rig.wall(), 50, 10)[2] > 0.9, "the new `hot` isn't muted: {:?}", at(&rig.wall(), 50, 10));
    }

    /// What a client draws the panel from, on the wire: effect names, declared inputs,
    /// the piece's own values and the current knobs; no shader source. It follows a
    /// write without streaming, and it's empty again when nothing plays.
    #[test]
    fn the_channel_carries_the_playing_pieces_layers() {
        let Some(mut rig) = Rig::new("layers", json!([reader()])) else { return };
        rig.frames(2);
        let (ctx, _) = rig.core.control_channel();
        let (sub, rx) = ctx.bus.subscribe(["feeds".to_string()].into_iter().collect());

        let inline = json!({ "inline": true,
            "wgsl": "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(f_param(0), 0.0, 0.0, 1.0) * mask; }\n",
            "inputs": [{ "name": "level", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0 }] });
        let mut layers = two_layers();
        layers.as_array_mut().unwrap().push(json!({ "id": "chain", "select": { "region": "right" }, "effect": "videoClip",
            "stages": [{ "id": "src", "effect": inline.clone(), "params": { "level": 0.25 } }] }));
        rig.cue("a", layers).unwrap();
        rig.frames(1);
        let cued = &rx.try_iter().last().expect("a cue emits").payload["crowd"];
        assert_eq!(cued["layers"], json!([]), "cued isn't playing");

        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(1);
        let state = rx.try_iter().last().expect("a go emits").payload["crowd"].clone();
        let layer = |id: &str| state["layers"].as_array().unwrap().iter().find(|l| l["id"] == id).unwrap().clone();
        let hot = layer("hot");
        assert_eq!(hot["effect"], json!("videoClip"));
        assert_eq!(hot["select"], json!({ "region": "left" }));
        assert_eq!(hot["params"]["gain"], json!(0.8));
        let gain = hot["inputs"].as_array().unwrap().iter().find(|i| i["name"] == "gain").expect("declared inputs");
        assert_eq!(gain["type"], json!("float"));
        assert!(gain["max"].is_number(), "with its range: {gain}");
        let stage = &layer("chain")["stages"][0];
        assert_eq!((&stage["id"], &stage["effect"]), (&json!("src"), &json!("inline")));
        assert_eq!(stage["inputs"][0]["name"], json!("level"));
        assert!(!state.to_string().contains("fn effect"), "no shader source on the channel");

        // A burst of writes: the first emits, the rest coalesce, the last always lands.
        let t0 = Instant::now();
        for i in 0..20 {
            rig.knob("hot", "gain", json!(0.1 + i as f32 * 0.01)).unwrap();
            rig.frames(1);
        }
        rig.knob("hot", "@mute", json!(1.0)).unwrap();
        rig.knob("src", "level", json!(0.75)).unwrap();
        let on_time = 2 + (t0.elapsed().as_millis() / KNOB_EMIT_INTERVAL.as_millis()) as usize;
        std::thread::sleep(KNOB_EMIT_INTERVAL);
        rig.frames(1);
        let emits: Vec<_> = rx.try_iter().collect();
        assert!(!emits.is_empty() && emits.len() <= on_time + 1, "{} emits for 22 writes, {on_time} due", emits.len());
        let last = &emits.last().unwrap().payload["crowd"]["overrides"];
        assert_eq!(last["hot"]["@mute"], json!(1.0));
        assert_eq!(last["src"]["level"], json!(0.75));

        std::thread::sleep(KNOB_EMIT_INTERVAL);
        rig.frames(5);
        assert!(rx.try_recv().is_err(), "nothing moved, nothing emitted");

        rig.go(Value::Null, 0.2, "now").unwrap();
        rig.frames(1);
        let cleared = &rx.try_iter().last().expect("a clear emits").payload["crowd"];
        assert_eq!((&cleared["layers"], &cleared["overrides"]), (&json!([]), &json!({})));
        ctx.bus.unsubscribe(sub);
    }

    /// Nothing to write to answers an error, by name, and changes nothing.
    #[test]
    fn a_knob_with_nothing_to_reach_is_refused() {
        let Some(mut rig) = Rig::new("knobbad", json!([reader()])) else { return };
        rig.frames(2);
        let refused = |rig: &Rig, feed: &str, layer: &str, param: &str, hint: &str| {
            let e = knob_on(&rig.core, feed, layer, param, json!(0.5)).unwrap_err();
            assert!(e.contains(hint), "{e}");
        };
        refused(&rig, "crowd", "hot", "gain", "no piece playing");
        rig.cue("a", two_layers()).unwrap();
        refused(&rig, "crowd", "hot", "gain", "no piece playing"); // cued isn't playing
        rig.go(json!("a"), 0.0, "now").unwrap();
        rig.frames(2);
        let before = rig.wall();

        refused(&rig, "nope", "hot", "gain", "no piece playing");
        refused(&rig, "crowd", "nope", "gain", "no layer");
        refused(&rig, "crowd", "hot", "nope", "no dial");
        refused(&rig, "crowd", "hot", "@solo", "no dial");
        refused(&rig, "crowd", "hot", "image", "no dial");
        // A retired pin from an older client: accepted, and it changes nothing.
        knob_on(&rig.core, "crowd", "hot", "@wall", json!(1.0)).expect("`@wall` is ignored, not refused");
        let (ctx, tx) = rig.core.control_channel();
        let req = rpc::JsonRpcRequest {
            jsonrpc: None,
            id: None,
            method: "param.set".into(),
            params: json!({ "feed": "crowd", "value": 0.5 }),
        };
        assert!(rpc::dispatch(&ctx, &tx, &req, &mut Actor::Ui).is_err(), "a feed write names its layer and dial");

        rig.frames(2);
        assert_eq!(rig.wall(), before);
        assert_eq!(rig.core.feed_parts().0.snapshot()["crowd"]["overrides"], json!({}));

        rig.go(Value::Null, 0.0, "now").unwrap();
        rig.frames(1);
        refused(&rig, "crowd", "hot", "gain", "no piece playing");
    }
}
