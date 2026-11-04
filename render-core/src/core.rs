//! Host-agnostic engine core (app-collapse Step 1).
//!
//! `Core` owns everything the engine *is* — GPU context, pass plan, driver
//! bus, OSC sink, effect registry, file watcher, telemetry bus, WS server —
//! and knows nothing about which windowing crate created the surface it
//! draws to. It receives a `wgpu::SurfaceTarget` (any raw-window-handle
//! carrier) at `init_gpu` time, so the same struct can be driven by:
//!
//! - `WinitHost` (`app.rs`) — the standalone `render-core` binary.
//! - A future TauriHost — the single-process collapse plan in
//!   `docs/TODO/single-process-collapse.md` (Step 2).
//!
//! State mutation stays single-writer (the render thread / whichever thread
//! the host drives Core from); inbound IPC commands are drained at frame
//! boundary in `poll_inbound`, mirroring the file-watcher path.
//!
//! Division of labour with the host:
//! - Host owns the window: creation, `request_redraw`, reading the inner
//!   size after an `AcquireError::Lost`, deciding when to exit.
//! - Core owns everything behind the surface, plus the render policies both
//!   hosts must share identically: the occlusion invariant (§3.1 — never
//!   touch the swapchain of a possibly-occluded window) and frame pacing.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::alignment::{self, AlignmentDoc, AlignmentState};
use crate::compositor::{resolve_effect_def, Carry, PassPlan};
use crate::drivers::{ClipFade, Crossfade, Masters, ParamOverrides, RateGate, SliderBank, Transport};
use crate::effects::{EffectKind, EffectRegistry, InputSlot};
use crate::feeds::{self, Feeds};
use crate::gpu::{
    FilePreviewUniforms, FinalPassUniforms, GpuContext, ImageEncoding, Leg, RegionIdentity, LayerParamsGpu,
    PreviewDraw, PreviewExtraUniforms, PreviewInput,
};
use crate::osc::{try_spawn, AudioFeatures, OscListener};
use crate::pack::LoadedPack;
use crate::probe::{
    self, Band, ProbeItemSpec, ProbeSession, ProbeThresholds, PROBE_NULL_KEY,
};
use crate::rpc::{
    self, parking_lot_lite::SwapValue, Actor, EngineCommand, PackInfo, PackInfoCell, RpcContext,
};
use crate::scene::{resolve_selector, SceneFile};
use crate::gpu_timing::GpuTimer;
use crate::perf::{self, GpuPass, Perf, Stage};
use crate::session::{self, SessionFile};
use crate::telemetry::{
    AudioSnapshot, Bus, ChangeLog, Connectivity, ConnectivityCell, DeckSnapshot, DriverSnapshot,
    FpsAccumulator, FrameCounts, HotReloadEvent, MastersState, PreviewSampler, ProbeReport,
};
use crate::watch::{ChangeKind, SceneWatcher};
use crate::video::ImageSource;
use crate::warm::{Precompiler, VerdictStore};
use crate::Cli;
use crate::ws;

/// §5.6 — when a bar-quantized promote starts its fade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantize {
    /// Fade starts on the next transport bar boundary (default) so the
    /// visual change lands on a downbeat.
    Bar,
    /// Fade starts immediately.
    Now,
}

/// §5.6 promote state machine. Re-entrancy contract (part of the RPC
/// surface, not UI polish — the auto-pilot playlist hits these paths
/// programmatically): a *pending* quantized promote is replaced by a newer
/// `promote`; while `Ramping`, both `promote` and `pull` are rejected.
enum PromotePhase {
    Idle,
    /// Waiting for the bar boundary after `armed_bar`.
    Pending {
        fade_ms: f32,
        armed_bar: u64,
    },
    /// Fade in flight — `mix` ramps 0→1 over `fade_ms` of wall time.
    /// While `gated`, the fade holds at 0 until every clip the design leg
    /// draws shows its playhead frame (`start` = when the TAKE armed).
    Ramping {
        start: Instant,
        fade_ms: f32,
        gated: bool,
    },
}

/// Longest a TAKE waits for the design leg's clips to show their playhead
/// frame — normally one or two frames after an idle design leg wakes; the
/// bound keeps a stuck decoder from ever blocking a TAKE.
const PROMOTE_CLIP_GATE: Duration = Duration::from_millis(250);

/// Which composite a preview view samples. Wire form of [`Leg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PreviewSource {
    Live,
    Design,
}

impl From<PreviewSource> for Leg {
    fn from(s: PreviewSource) -> Self {
        match s {
            PreviewSource::Live => Leg::Live,
            PreviewSource::Design => Leg::Design,
        }
    }
}

/// What the native preview view shows (docs/TODO/native-preview-underlay.md
/// D3). One parameter block for every room — Perform, Prepare and Align
/// differ only in values. Set by the host alongside the slot rect.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PreviewParams {
    /// Which composite; `None` follows the deck toggle (`preview.setSource`).
    /// Ignored when `program` is set.
    pub source: Option<PreviewSource>,
    /// The exact projector final pass: promote mix, live masters, the §2.8
    /// warp (LUT indexed by uv) and the §3.6 test pattern.
    pub program: bool,
    /// Final multiply, 1.0 = off.
    pub dim: f32,
    /// Surface photo (`pack.json` `surface`) added under the light; 0 = off.
    pub photo_weight: f32,
    /// The composite itself; 0 = photo only.
    pub light_weight: f32,
    /// Surface shine-through, 0..1: when set, replaces `photo_weight` /
    /// `light_weight` with the physical approximation in `final_pass.wgsl`
    /// (`shaders/wall_model.wgsl`): 0 = pure light on a black wall, 1 = the
    /// light reflected off the photographed wall plus the wall under room
    /// light. Each UI view keeps its own value.
    pub surface: Option<f32>,
    /// How bright the room is, 0..1: from the darkened surface (0) to the pack's
    /// bright crop (`surface_lit`, 1, shown in full at `surface` 1), without
    /// changing how the light reflects. The mix is baked once per value into a
    /// cached texture. No such photo = dark.
    pub surface_lit: f32,
    /// Studio file preview (studio plan P1): show the file opened with
    /// `preview.file` instead of any leg — the shell's `"studio"` slot sets
    /// it. Every other field is ignored, and neither leg renders for it.
    pub file: bool,
}

impl Default for PreviewParams {
    /// Perform's monitor: the deck-toggle leg, no warp, no photo.
    fn default() -> Self {
        Self {
            source: None,
            program: false,
            dim: 1.0,
            photo_weight: 0.0,
            light_weight: 1.0,
            surface: None,
            surface_lit: 0.0,
            file: false,
        }
    }
}

/// Studio file preview (P1): one media file opened outside any scene and
/// played into the native preview while `PreviewParams::file` is set. Its
/// own decode thread (a clip) and playhead (wall clock since open, looping);
/// it never touches either leg. Dropping it ends the decode thread.
struct FilePreview {
    path: PathBuf,
    source: ImageSource,
    bind_group: wgpu::BindGroup,
    opened: Instant,
}

/// §5.6 design leg — the AI/operator scratchpad. `None` on single-leg
/// (headless) runs, where the engine collapses to exactly its pre-two-deck
/// behaviour.
struct DesignLeg {
    scene: SceneFile,
    plan: Option<PassPlan>,
    /// The leg's scene JSON — also what the design autosave persists.
    raw: String,
    /// Set on every applied design edit; the autosave debounces on it.
    autosave_dirty_at: Option<Instant>,
}

/// A design-scene apply that is waiting on its probe verdict. Carries the
/// parsed scene + raw JSON forward so the swap happens only after the probe
/// clears, plus the (optional) RPC reply channel to unblock.
struct PendingDesignApply {
    scene: SceneFile,
    raw: String,
    target_label: String,
    /// §5.10 — who caused this apply; carried into the change ring and the
    /// hot_reload correlation stamp when the probe resolves.
    actor: Actor,
    reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
    started: Instant,
    stage: ApplyStage,
}

/// A pipeline the design leg doesn't have yet (see `analyze_new_pipelines`).
struct NewPipeline {
    key: String,
    wgsl: std::sync::Arc<crate::gpu::EffectSource>,
    label: String,
    params: LayerParamsGpu,
    /// shader-memory K13: what the probe runs per draw.
    memory: crate::effects::MemoryShape,
}

/// Where a design apply with new pipelines stands. Neither stage blocks the
/// render thread: the compile runs on the shadow device (`warm.rs`), the probe
/// a few ms per frame.
enum ApplyStage {
    Compiling {
        new: Vec<NewPipeline>,
        waiting: std::collections::HashSet<String>,
        error: Option<String>,
    },
    Probing(ProbeSession),
}

impl PendingDesignApply {
    /// Would this apply's in-flight work clear all of `keys`?
    fn covers(&self, keys: &[&str]) -> bool {
        keys.iter().all(|k| match &self.stage {
            ApplyStage::Compiling { new, .. } => new.iter().any(|n| n.key == *k),
            ApplyStage::Probing(s) => s.probed().any(|(key, _)| key == *k),
        })
    }
}

/// When the background warm-up may run its test frames.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EffectWarm {
    Off,
    /// Only while the projector output isn't visible (the default): a test
    /// frame must never cost the audience a frame.
    WhileOutputOff,
    /// Regardless of the output, for the bench (which has no window).
    Always,
}

/// An effect being prepared before anyone clicks it.
struct WarmItem {
    key: String,
    label: String,
    wgsl: std::sync::Arc<crate::gpu::EffectSource>,
    params: LayerParamsGpu,
    memory: crate::effects::MemoryShape,
}

/// Background warm-up state (`Core::step_warm`), one effect at a time.
#[derive(Default)]
struct WarmState {
    queue: std::collections::VecDeque<WarmItem>,
    compiling: Option<WarmItem>,
    /// Compiled under a holding key, waiting for a test.
    untested: std::collections::VecDeque<WarmItem>,
    session: Option<ProbeSession>,
}

/// Cache keys for pipelines still under test. A pipeline under its real key
/// means "cleared to enter design", so a test subject must not sit there.
const APPLY_HOLD_PREFIX: &str = "probing:";
const WARM_HOLD_PREFIX: &str = "warm:";

/// A compile on the real device taking this long means the shadow device's
/// work didn't reach the OS shader cache (it normally takes ~0.5 ms).
const COLD_COMPILE_WARN: Duration = Duration::from_millis(5);

pub struct Core {
    pack: LoadedPack,
    /// The **live** leg's scene — what the projector plays (§5.6).
    scene: SceneFile,
    scene_path: PathBuf,

    /// §5.6 two-deck mode: on whenever a control surface exists
    /// (`--ws-addr` set — both the WS server and the in-process Tauri host
    /// use it). Headless-only runs collapse to a single live leg exactly as
    /// pre-two-deck: watcher binds live, no design composite is allocated.
    two_leg: bool,
    /// The design leg (scratchpad). `Some` after `init_gpu` in two-leg mode.
    design: Option<DesignLeg>,
    /// Live-leg scene JSON, served by `scene.getState { leg: "live" }`.
    live_scene_state: Arc<SwapValue>,

    /// §5.6 promote machinery — see [`PromotePhase`].
    promote: PromotePhase,
    /// Live→design crossfade position (0..1) fed into the final pass.
    mix: f32,
    /// Which composite the native preview samples (LIVE ⇄ DESIGN toggle).
    preview_source: Leg,
    /// Throttle for the ~10 Hz deck trickle while a fade ramps.
    last_deck_emit: Instant,

    /// §5.6 pre-flight probe: operator thresholds (shared inline with the
    /// WS thread), the calibrated fixed-floor measurement, and the pending
    /// apply whose probe is in flight (at most one — a newer apply
    /// supersedes it).
    probe_thresholds: Arc<ProbeThresholds>,
    probe_overhead_ms: Option<f32>,
    pending_apply: Option<PendingDesignApply>,
    /// Pictures rendered outside either leg, read by ordinary layers (`feeds.rs`).
    feeds: Feeds,
    /// The edge-fade bake running off-thread, and whether another edit came in
    /// meanwhile ([`Core::request_feather_bake`]).
    feather_job: Option<crossbeam_channel::Receiver<crate::feather::Baked>>,
    feather_rebake: bool,
    /// Compiles effect shaders off the render thread (`warm.rs`). Spawned on
    /// the first two-leg use.
    precompiler: Option<Precompiler>,
    verdicts: Option<VerdictStore>,
    effect_warm: EffectWarm,
    warm: WarmState,
    effects_dir: Option<PathBuf>,
    registry: EffectRegistry,
    transport: Transport,
    audio_state: Arc<AudioFeatures>,

    /// Kept alive for the lifetime of the engine — the OSC recv thread is
    /// detached and pumps `audio_state` from the audio feature server.
    _osc_listener: Option<OscListener>,

    /// §5.10 — design rev counter + boot epoch + change ring, shared with
    /// the RPC surface (status headers, `changes.list`, `base_rev` CAS).
    changes: Arc<ChangeLog>,

    /// Telemetry bus shared with the WS server (if any). Always present;
    /// when no subscribers are attached, emission is a noop write to a
    /// shared registry.
    bus: Bus,

    /// Shared latest-good-scene JSON snapshot. Read by `scene.getState` over
    /// IPC; written by the engine on every successful load/reload. Held as
    /// `Arc` so the WS server reads from the same value without grabbing a
    /// mutex on the Core.
    scene_state: Arc<SwapValue>,

    /// Inbound command channel from control-surface consumers (WS server
    /// and/or an embedding host). Drained at frame boundary. Always present;
    /// headless without `--ws-addr` it simply never receives anything.
    cmd_rx: crossbeam_channel::Receiver<EngineCommand>,

    /// Sender half of `cmd_rx`, cloned out to consumers via
    /// [`Core::control_channel`]. Core keeps one so the channel can be
    /// handed out after construction; command-channel-closed detection
    /// relies on the *receiver* (dropped with Core) going away.
    cmd_tx: crossbeam_channel::Sender<EngineCommand>,

    /// The same read-only/inline-dispatch context the WS server uses,
    /// exposed to embedding hosts via [`Core::control_channel`].
    rpc_ctx: RpcContext,

    /// Kept to keep the WS accept thread alive. `Some` only with
    /// `--ws-addr` — also the connectivity pill's "ws" cell.
    ws_handle: Option<ws::ServerHandle>,

    // Lazily initialised once the host hands over a surface target
    // (`init_gpu`) — for winit that's when `resumed` fires (0.30 contract).
    gpu: Option<GpuContext>,
    plan: Option<PassPlan>,
    watcher: Option<SceneWatcher>,

    fps: FpsAccumulator,
    preview: PreviewSampler,
    /// What the final-pass / native-preview uniform buffers last received —
    /// re-uploaded only on change (every `write_buffer` is a staging
    /// allocation). Reset whenever those buffers are recreated.
    last_final_uniforms: Option<FinalPassUniforms>,
    last_preview_uniforms: Option<(PreviewInput, FinalPassUniforms, PreviewExtraUniforms)>,
    audio_was_fresh: Option<bool>,
    last_audio_pill: Instant,
    /// `AudioFeatures::features_rev` at the last `audio_features` emit.
    audio_features_rev: Option<u64>,

    /// **Live-leg** `ui.slider` values, shared with the WS server
    /// (`param.set {leg:"live"}`).
    sliders: Arc<SliderBank>,

    /// §5.4 **live-leg** masters — operator-owned globals shared with the WS
    /// server (`master.set`). Never reachable from scene.json.
    masters: Arc<Masters>,

    /// §5.4 crossfade-time master — engine-wide default promote fade
    /// (seconds), shared with the WS server. Not per leg (see [`Crossfade`]).
    crossfade: Arc<Crossfade>,
    /// The clip-fade master, read when a plan replaces another.
    clip_fade: Arc<ClipFade>,
    /// Native preview rate (host-set, `set_preview_max_hz`; the app's UI
    /// rate) + this frame's verdict. Off in the bench and headless by default.
    preview_gate: RateGate,
    preview_due: bool,
    /// Composites rendered, per leg (the bench reports these as rates).
    composites_live: u64,
    composites_design: u64,

    /// §5.5 **live-leg** per-layer scalar overrides, shared with the WS
    /// server (`param.set {layer, param, value}`).
    overrides: Arc<ParamOverrides>,

    /// §5.6 full-control-switch: the design leg's own control state — the
    /// deck toggle switches the *entire* control surface between legs, so
    /// tuning design (speed, brightness, knobs…) never touches the show.
    /// Promote copies design→live (what you previewed is what goes live);
    /// pull copies live→design. On single-leg runs these alias the live
    /// Arcs and `design_transport` is simply never stepped.
    design_sliders: Arc<SliderBank>,
    design_masters: Arc<Masters>,
    design_overrides: Arc<ParamOverrides>,
    design_transport: Transport,

    /// §5.3 session sidecar path (`session.json` next to the scene) + the
    /// calibration loaded from it. `session_calibration` takes precedence
    /// over the deprecated scene.json field and is the only calibration the
    /// engine ever writes back.
    session_path: PathBuf,
    session_calibration: Option<[[f32; 3]; 3]>,
    scene_calib_warned: bool,

    /// §5.14 alignment layer — engine-wide (not per leg), shared with the WS
    /// surface so a headless camera script drives the same state the Align
    /// tab does. Deliberately *not* scene content: `scene.load`, promote/pull
    /// and agent authoring never touch it.
    alignment: Arc<AlignmentState>,
    alignment_path: PathBuf,
    /// `overlay.set`. Engine-wide and runtime-only, like the test patterns.
    overlay: crate::overlay::Overlay,

    /// Epoch-ms stamp of the last operator-state change (0 = clean). Written
    /// by the WS thread on master/knob changes; `poll_inbound` debounces the
    /// sidecar write on it.
    session_dirty: Arc<AtomicU64>,

    /// Flipped by SIGTERM/SIGINT — `poll_inbound` snapshots the session and
    /// requests a host exit (§5.11 power-blink snapshot).
    term_flag: Arc<AtomicBool>,
    exit_requested: bool,

    /// True while the OS reports the projector window fully occluded. On
    /// macOS an occluded window's swapchain throttles to ~1 Hz and
    /// `get_current_texture()` blocks the render thread for up to a second
    /// per frame — so while occluded the host must render via
    /// `render_offscreen_frame` (preview + telemetry stay live) and never
    /// call `redraw`.
    occluded: bool,

    /// App-collapse Step 3: present the native preview surface this frame.
    /// Host-owned (React slot visibility ∧ preview-window occlusion) — the
    /// same §3.1 rule applies to the preview swapchain, so this must be
    /// false whenever the preview window might be occluded.
    preview_visible: bool,
    /// What the native preview view shows (host-set with the slot rect).
    preview_params: PreviewParams,
    /// `preview.file` — the Studio monitor's source (P1).
    file_preview: Option<FilePreview>,
    /// What the file-preview uniform buffer last received.
    last_file_uniforms: Option<FilePreviewUniforms>,

    // Telemetry emit pacing.
    last_drivers_emit: Instant,
    last_audio_emit: Instant,

    /// Frame-pacing state. `frame_budget` is the minimum time we want between
    /// consecutive frames (derived from `--frame-cap-hz`);
    /// `last_redraw_request` is when we last released one. `None` budget
    /// disables the cap (`--frame-cap-hz 0`).
    frame_budget: Option<Duration>,
    last_redraw_request: Option<Instant>,

    /// Perf-monitor PM1 — per-stage frame profiler (`perf` channel). Every
    /// stage of the per-frame host contract is a span into it; see
    /// `perf.rs` for the hot-path rules.
    perf: Perf,
    /// PM2 GPU timing stride (`--gpu-timing`; 0 = off, also with
    /// `--perf off`) and the timer, created with the GPU context when the
    /// adapter offers timestamp queries.
    gpu_timing_every: u32,
    gpu_timer: Option<GpuTimer>,
}

impl Core {
    /// Everything that can be built before a window exists: pack + scene
    /// load, effect registry, OSC listener, telemetry bus, WS server.
    /// GPU resources arrive later via [`Core::init_gpu`].
    pub fn new(cli: &Cli) -> Result<Self> {
        Self::with_topology(cli, cli.ws_addr.is_some())
    }

    /// [`Core::new`] with the §5.6 topology chosen explicitly instead of
    /// inferred from `--ws-addr`. The PM3 bench host (`bench.rs`) uses it
    /// to run the operator app's two-leg topology without a WS server.
    pub fn with_topology(cli: &Cli, two_leg: bool) -> Result<Self> {
        let scene_path = cli.scene.canonicalize().with_context(|| {
            format!("resolving --scene path {}", cli.scene.display())
        })?;
        let scene = SceneFile::load(&scene_path)?;
        let pack_dir_raw = match &cli.pack {
            Some(p) => p.clone(),
            None => scene.pack_dir(&scene_path),
        };
        let pack_dir = pack_dir_raw
            .canonicalize()
            .with_context(|| format!("resolving pack dir {}", pack_dir_raw.display()))?;
        let pack = LoadedPack::load(&pack_dir)?;
        log::info!(
            "loaded pack {} ({} regions @ {}x{})",
            pack_dir.display(),
            pack.region_count,
            pack.atlas_width,
            pack.atlas_height,
        );

        let effects_dir = match &cli.effects {
            Some(p) => Some(p.clone()),
            None => {
                let default = scene_path
                    .parent()
                    .map(|p| p.join("effects"))
                    .unwrap_or_else(|| PathBuf::from("effects"));
                if default.exists() {
                    Some(default)
                } else {
                    None
                }
            }
        };
        if let Some(d) = &effects_dir {
            log::info!("watching effects dir {}", d.display());
        }
        let registry = EffectRegistry::new(effects_dir.clone());

        let transport = Transport::new(scene.transport.bpm);
        let audio_state = AudioFeatures::new();
        let osc_listener = if cli.no_osc {
            log::info!("OSC ingest disabled (--no-osc)");
            None
        } else {
            try_spawn(Arc::clone(&audio_state), cli.osc_addr)
        };

        let bus = Bus::new();
        crate::telemetry::set_global_bus(&bus);
        let scene_state = Arc::new(SwapValue::new());
        let live_scene_state = Arc::new(SwapValue::new());
        // Seed both legs' state with what's on disk so `scene.getState`
        // returns something even before the first hot-reload. At boot the
        // legs are identical by construction.
        if let Ok(raw) = std::fs::read_to_string(&scene_path) {
            scene_state.set(raw.clone());
            live_scene_state.set(raw);
        }

        // §5.6: a control surface (WS server — set by the Tauri host too)
        // means the two-deck topology; headless-only runs stay single-leg
        // (`two_leg`, decided by the caller — see `Core::new`).

        let sliders = SliderBank::new();
        let masters = Masters::new();
        let overrides = ParamOverrides::new();
        // §5.6 full-control-switch: the design leg owns its control state.
        // Single-leg aliases the live Arcs so the `leg` RPC param is a no-op.
        let (design_sliders, design_masters, design_overrides) = if two_leg {
            (SliderBank::new(), Masters::new(), ParamOverrides::new())
        } else {
            (
                Arc::clone(&sliders),
                Arc::clone(&masters),
                Arc::clone(&overrides),
            )
        };
        let design_transport = Transport::new(scene.transport.bpm);
        // §5.4 crossfade-time master — engine-wide (not per leg).
        let crossfade = Crossfade::new();
        let clip_fade = ClipFade::new();
        let probe_thresholds = ProbeThresholds::new();
        let session_dirty = Arc::new(AtomicU64::new(0));

        // §5.3 — restore operator state from the session sidecar before the
        // WS surface (or the first frame) can observe defaults.
        let session_path = session::session_path(&scene_path);
        let mut session_calibration = None;
        match session::load(&session_path) {
            Ok(Some(s)) => {
                session_calibration = s.projector_calibration;
                if let Some(m) = &s.masters {
                    masters.restore(m);
                }
                if let Some(cf) = s.crossfade {
                    crossfade.set(cf);
                }
                if let Some(seconds) = s.clip_fade {
                    clip_fade.set_seconds(seconds);
                }
                if let Some(mode) = s.clip_fade_mode {
                    clip_fade.set_mode(mode);
                }
                for (name, value) in &s.params {
                    sliders.set(name, *value);
                }
                for (layer, params) in &s.overrides {
                    for (param, value) in params {
                        overrides.set(layer, param, *value);
                    }
                }
                if let Some(pt) = &s.cost_thresholds {
                    probe_thresholds.restore(pt);
                }
                // §5.6 — both legs boot with the same operator state (the
                // sidecar persists the live/show truth); they diverge only
                // through leg-targeted writes.
                if two_leg {
                    design_masters.copy_from(&masters);
                    design_sliders.copy_from(&sliders);
                    design_overrides.copy_from(&overrides);
                }
                log::info!(
                    "restored session sidecar {} ({} knobs, {} overrides{})",
                    session_path.display(),
                    s.params.len(),
                    s.overrides.values().map(|m| m.len()).sum::<usize>(),
                    if session_calibration.is_some() {
                        ", calibration"
                    } else {
                        ""
                    }
                );
            }
            Ok(None) => {}
            Err(err) => log::warn!(
                "ignoring session sidecar {}: {err:#}",
                session_path.display()
            ),
        }
        // Seed the sticky masters channel so late subscribers see the
        // restored values, not defaults.
        bus.emit_masters(MastersState {
            live: masters.snapshot(),
            design: design_masters.snapshot(),
            crossfade: crossfade.seconds(),
            clip_fade: clip_fade.seconds(),
            clip_fade_mode: clip_fade.mode(),
        });

        // §5.14 — the alignment document. Its own file, not `session.json`:
        // distinct writer (a camera script owns this content in a way it
        // never owns knob state), distinct size class (a dense field lands
        // here later), distinct lifecycle (rewritten on every drag).
        let alignment_path = alignment::alignment_path(&scene_path);
        let alignment = Arc::new(load_alignment(
            &alignment_path,
            session_calibration.or(scene.projector_calibration),
        ));
        bus.emit_alignment(alignment.to_json());

        // §5.11 — a termination signal snapshots the session before exit, so
        // a power-blink/systemd-stop comes back close to where it was.
        let term_flag = Arc::new(AtomicBool::new(false));
        #[cfg(unix)]
        {
            for sig in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
                if let Err(err) = signal_hook::flag::register(sig, Arc::clone(&term_flag)) {
                    log::warn!("could not register signal {sig}: {err}");
                }
            }
        }

        // Command channel + inline-dispatch context always exist so an
        // embedding host (app-collapse Step 2) can attach via
        // `control_channel` even without a WS server. Headless with no
        // consumers, the channel just stays empty.
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let changes = Arc::new(ChangeLog::new());
        let perf = Perf::new(cli.perf == crate::PerfMode::On);
        if !perf.on() {
            log::info!("perf monitor off (--perf off)");
        }
        let gpu_timing_every = if perf.on() { cli.gpu_timing } else { 0 };
        let feeds = Feeds::default();
        let rpc_ctx = RpcContext {
            pack: Arc::new(PackInfoCell::new(PackInfo::from_pack(&pack))),
            changes: Arc::clone(&changes),
            scene_state: Arc::clone(&scene_state),
            scene_dir: scene_dir(&scene_path).to_path_buf(),
            live_scene_state: Arc::clone(&live_scene_state),
            effects_dir: effects_dir.clone(),
            bus: bus.clone(),
            sliders: Arc::clone(&sliders),
            masters: Arc::clone(&masters),
            crossfade: Arc::clone(&crossfade),
            clip_fade: Arc::clone(&clip_fade),
            overrides: Arc::clone(&overrides),
            design_sliders: Arc::clone(&design_sliders),
            design_masters: Arc::clone(&design_masters),
            design_overrides: Arc::clone(&design_overrides),
            feed_knobs: feeds.knobs(),
            session_dirty: Arc::clone(&session_dirty),
            probe_thresholds: Arc::clone(&probe_thresholds),
            alignment: Arc::clone(&alignment),
            perf: Arc::clone(perf.shared()),
        };
        let ws_handle = match cli.ws_addr {
            Some(addr) => Some(
                ws::serve(addr, cmd_tx.clone(), rpc_ctx.clone())
                    .context("starting WS server")?,
            ),
            None => None,
        };

        let frame_budget = if cli.frame_cap_hz == 0 {
            None
        } else {
            Some(Duration::from_secs_f64(1.0 / cli.frame_cap_hz as f64))
        };
        if let Some(b) = frame_budget {
            log::info!(
                "frame cap: {} Hz (~{:.2} ms/frame)",
                cli.frame_cap_hz,
                b.as_secs_f64() * 1000.0
            );
        } else {
            log::info!("frame cap disabled (--frame-cap-hz 0)");
        }

        if two_leg {
            log::info!("two-deck mode: authoring targets the design leg; `promote` goes live");
        }

        Ok(Self {
            pack,
            scene,
            scene_path,
            two_leg,
            design: None,
            live_scene_state,
            promote: PromotePhase::Idle,
            mix: 0.0,
            preview_source: Leg::Design,
            last_deck_emit: Instant::now(),
            probe_thresholds,
            probe_overhead_ms: None,
            pending_apply: None,
            feeds,
            feather_job: None,
            feather_rebake: false,
            precompiler: None,
            verdicts: None,
            effect_warm: EffectWarm::WhileOutputOff,
            warm: WarmState::default(),
            effects_dir,
            registry,
            transport,
            audio_state,
            _osc_listener: osc_listener,
            changes,
            bus,
            scene_state,
            cmd_rx,
            cmd_tx,
            rpc_ctx,
            ws_handle,
            gpu: None,
            plan: None,
            watcher: None,
            fps: FpsAccumulator::new(),
            preview: PreviewSampler::new(),
            last_final_uniforms: None,
            last_preview_uniforms: None,
            audio_was_fresh: None,
            last_audio_pill: Instant::now(),
            audio_features_rev: None,
            sliders,
            masters,
            crossfade,
            clip_fade,
            preview_gate: RateGate::default(),
            preview_due: false,
            composites_live: 0,
            composites_design: 0,
            overrides,
            design_sliders,
            design_masters,
            design_overrides,
            design_transport,
            session_path,
            session_calibration,
            scene_calib_warned: false,
            alignment,
            alignment_path,
            overlay: Default::default(),
            session_dirty,
            term_flag,
            exit_requested: false,
            occluded: false,
            preview_visible: false,
            preview_params: PreviewParams::default(),
            file_preview: None,
            last_file_uniforms: None,
            last_drivers_emit: Instant::now(),
            last_audio_emit: Instant::now(),
            frame_budget,
            last_redraw_request: None,
            perf,
            gpu_timing_every,
            gpu_timer: None,
        })
    }

    /// Bring up the GPU against any surface target — a winit `Arc<Window>`,
    /// a tao window's raw handle, anything `Into<wgpu::SurfaceTarget>`.
    /// `width`/`height` are the target's current inner size in physical
    /// pixels (Core can't query a raw handle for its size).
    ///
    /// Idempotent: a second call is a no-op, mirroring the old
    /// `resumed`-fires-twice guard.
    pub fn init_gpu(
        &mut self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<()> {
        if self.gpu.is_some() {
            return Ok(());
        }
        let gpu = pollster::block_on(GpuContext::new(
            target,
            width,
            height,
            &self.pack,
            self.two_leg,
            self.gpu_timing_every > 0,
        ))
        .context("initialising wgpu")?;
        self.adopt_gpu(gpu)
    }

    /// Perf-monitor PM3 `--bench`: bring up the GPU with no window — the
    /// final pass renders into an offscreen `width × height` texture
    /// (see `GpuContext::new_offscreen`). The host then drives `redraw`
    /// exactly as a windowed host does; `acquire` is the offscreen
    /// backpressure (two submits in flight; `vsync_hz` = `--paced`).
    pub fn init_gpu_offscreen(&mut self, width: u32, height: u32, vsync_hz: Option<f64>) -> Result<()> {
        if self.gpu.is_some() {
            return Ok(());
        }
        let gpu = pollster::block_on(GpuContext::new_offscreen(
            width,
            height,
            vsync_hz,
            &self.pack,
            self.two_leg,
            self.gpu_timing_every > 0,
        ))
        .context("initialising wgpu (offscreen)")?;
        self.adopt_gpu(gpu)
    }

    /// Everything after the GPU context exists: timer, alignment output
    /// size, live + design plans, design-draft restore, watcher.
    fn adopt_gpu(&mut self, gpu: GpuContext) -> Result<()> {
        if gpu.timestamps_supported {
            let timer = GpuTimer::new(&gpu.device, &gpu.queue, gpu.backend(), self.gpu_timing_every);
            log::info!(
                "perf GPU timing on: 1 frame in {}, {} ns/tick",
                timer.every(),
                timer.period_ns()
            );
            self.perf.set_gpu_timing(timer.period_ns(), timer.every());
            self.gpu_timer = Some(timer);
        }
        // §5.14 — publish the output size the alignment document is expressed
        // against before any client can read it.
        let (lut_w, lut_h) = gpu.warp_size();
        self.alignment.set_output(lut_w, lut_h);
        self.bus.emit_alignment(self.alignment.to_json());
        if self.two_leg {
            self.verdicts = Some(VerdictStore::open(
                scene_dir(&self.scene_path),
                &gpu.adapter_info().name,
                gpu.composite_width,
                gpu.composite_height,
            ));
        }
        let mut gpu = gpu;
        // Surface reads (shader-memory S1–S4): decode + bake on workers from here
        // on, landing between frames (`poll_surface`).
        gpu.surface.async_loads = true;
        gpu.ensure_conditioning(scene_dir(&self.scene_path), &self.pack);
        self.gpu = Some(gpu);
        self.last_final_uniforms = None;
        self.last_preview_uniforms = None;
        // The atlas now lives on the GPU; drop the CPU-side copy.
        self.pack.mask_atlas = Vec::new();
        self.pack.mask_atlas.shrink_to_fit();
        let _ = self.rebuild_plan();

        // §5.6 — the design leg boots as a copy of live (same scene, its own
        // plan + composite), then a crash-saved draft is offered back into
        // it (probe-gated like any other design apply).
        if self.two_leg {
            let raw = self
                .scene_state
                .get()
                .unwrap_or_else(|| String::from("{}"));
            let plan = {
                let Self {
                    gpu,
                    pack,
                    registry,
                    scene,
                    scene_path,
                    plan: live,
                    ..
                } = self;
                let carry = live.as_ref().map_or(Carry::Fresh, Carry::Mirror);
                gpu.as_mut()
                    .and_then(|g| match PassPlan::build(g, pack, scene, registry, scene_dir(scene_path), carry) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            log::error!("design leg initial build failed: {e:#}");
                            None
                        }
                    })
            };
            self.design = Some(DesignLeg {
                scene: self.scene.clone(),
                plan,
                raw: raw.clone(),
                autosave_dirty_at: None,
            });
            // Design clock starts in lockstep with live (§5.6 — they
            // diverge only when the operator bends design speed/tempo).
            self.design_transport.sync_from(&self.transport);
            self.emit_deck();

            // §5.6 design-leg autosave restore: a crash mid-design must not
            // eat the draft.
            let autosave = design_autosave_path(&self.scene_path);
            match std::fs::read_to_string(&autosave) {
                Ok(draft) if draft != raw => {
                    log::info!(
                        "restoring design draft from {} (differs from scene.json)",
                        autosave.display()
                    );
                    self.apply_design_scene(draft, "design-autosave", Actor::System, None);
                }
                _ => {}
            }
        }

        match SceneWatcher::new(&self.scene_path, self.effects_dir.as_deref()) {
            Ok(w) => self.watcher = Some(w),
            Err(err) => log::warn!("hot-reload disabled: {err:#}"),
        }
        self.warm_enqueue();
        Ok(())
    }

    /// §5.10 — emit a `hot_reload` event stamped with the correlation
    /// triplet `{epoch, rev, actor}` (rev = current design rev *after* any
    /// ring record for this event).
    fn emit_hot(
        &self,
        target: &str,
        ok: bool,
        elapsed_ms: f32,
        message: Option<String>,
        probe: Option<ProbeReport>,
        actor: Actor,
    ) {
        self.bus.emit_hot_reload(HotReloadEvent {
            target: target.into(),
            ok,
            elapsed_ms,
            message,
            probe,
            epoch: self.changes.epoch(),
            rev: self.changes.rev(),
            actor: actor.as_str().into(),
        });
    }

    /// Build the **live** plan from the live scene. Used at boot and on
    /// single-leg (headless) reloads; two-leg mutations go through
    /// [`Core::apply_design_scene`] instead.
    fn rebuild_plan(&mut self) -> Result<()> {
        let Some(gpu) = self.gpu.as_mut() else {
            return Ok(());
        };
        let started = Instant::now();
        match PassPlan::build(
            gpu,
            &self.pack,
            &self.scene,
            &self.registry,
            scene_dir(&self.scene_path),
            self.plan.as_ref().map_or(Carry::Fresh, Carry::Replace),
        ) {
            Ok(mut plan) => {
                if let Some(prev) = &mut self.plan {
                    let dir = scene_dir(&self.scene_path);
                    plan.begin_clip_fades(gpu, &self.pack, &self.registry, dir, prev, self.clip_fade.spec());
                }
                log::info!("scene plan built ({} layer passes)", plan.layer_passes.len());
                let warnings = plan_warnings(&plan);
                self.plan = Some(plan);
                self.gc_pipelines();
                self.emit_hot(
                    "scene",
                    true,
                    started.elapsed().as_secs_f32() * 1000.0,
                    warnings,
                    None,
                    Actor::System,
                );
                self.transport.set_bpm(self.scene.transport.bpm);
                // §5.14 — calibration is now the alignment layer, in
                // `alignment.json`. Both legacy matrix fields
                // (scene.json's and session.json's) are boot-time migration
                // sources only: read once, never written, ignored thereafter.
                if self.scene.projector_calibration.is_some() && !self.scene_calib_warned {
                    log::warn!(
                        "scene.json projectorCalibration is deprecated — alignment now \
                         lives in the engine-written alignment.json (§5.14); the scene \
                         value was only ever a boot-time migration source and is \
                         ignored from here"
                    );
                    self.scene_calib_warned = true;
                }
                Ok(())
            }
            Err(err) => {
                log::error!("rejecting scene update: {err:#}");
                self.emit_hot(
                    "scene",
                    false,
                    started.elapsed().as_secs_f32() * 1000.0,
                    Some(format!("{err:#}")),
                    None,
                    Actor::System,
                );
                Err(err)
            }
        }
    }

    fn reload_scene(&mut self) {
        match std::fs::read_to_string(&self.scene_path) {
            // The UI saves via `scene.load` IPC *and* writes to disk; the
            // file watcher then fires on our own write. Skip the redundant
            // rebuild when the on-disk content matches the authoring leg
            // (design in two-leg mode — §5.6 blanket leg rule).
            Ok(raw) if self.scene_state.get().as_deref() == Some(raw.as_str()) => {
                log::debug!("scene reload skipped (content unchanged)");
            }
            Ok(raw) if self.two_leg => {
                // §5.6 blanket leg rule: the watcher authors the design leg.
                log::info!("hot-reloading {} into the design leg", self.scene_path.display());
                self.apply_design_scene(raw, "scene", Actor::System, None);
            }
            Ok(raw) => match SceneFile::parse(&raw) {
                Ok(scene) => {
                    log::info!("hot-reloaded {}", self.scene_path.display());
                    self.scene = scene;
                    if self.rebuild_plan().is_ok() {
                        self.scene_state.set(raw.clone());
                        self.live_scene_state.set(raw);
                        self.changes.record(
                            &self.bus,
                            Actor::System.as_str(),
                            "layers",
                            "scene hot-reloaded from disk",
                        );
                    }
                }
                Err(err) => {
                    log::error!(
                        "ignoring scene reload (parse failed): {err:#}; previous plan remains active"
                    );
                    self.emit_hot(
                        "scene",
                        false,
                        0.0,
                        Some(format!("{err:#}")),
                        None,
                        Actor::System,
                    );
                }
            },
            Err(err) => {
                log::error!("ignoring scene reload (read failed): {err:#}");
                self.emit_hot(
                    "scene",
                    false,
                    0.0,
                    Some(format!("{err:#}")),
                    None,
                    Actor::System,
                );
            }
        }
    }

    fn reload_effects(&mut self) {
        let changed = self.registry.rescan_disk();
        if changed.is_empty() {
            return;
        }
        // Content-derived pipeline keys (§5.6): an edited effect resolves to
        // a *new* key, so nothing is evicted here — the live leg keeps
        // drawing its old pipeline and the GC after the next successful swap
        // collects orphans. (The pre-two-deck remove-by-key here was the
        // silent-skip-on-cache-miss failure mode the roadmap closes.)
        log::info!("effects changed on disk: {:?}", changed);
        if self.two_leg {
            self.warm_enqueue();
            let raw = self
                .design
                .as_ref()
                .map(|d| d.raw.clone())
                .or_else(|| self.scene_state.get());
            if let Some(raw) = raw {
                self.apply_design_scene(raw, "effects", Actor::System, None);
            }
        } else {
            let _ = self.rebuild_plan();
        }
    }

    /// Apply a scene from raw JSON straight onto the **live** leg. This is
    /// the single-leg (headless) path; two-leg authoring goes through
    /// [`Core::apply_design_scene`] + `promote`.
    pub fn apply_scene_json(&mut self, raw: &str) -> Result<()> {
        let scene = SceneFile::parse(raw)?;
        self.scene = scene;
        self.rebuild_plan()?;
        self.scene_state.set(raw.to_string());
        self.live_scene_state.set(raw.to_string());
        Ok(())
    }

    /// `scene.load` / `scene.reload` entry point (render thread). Two-leg:
    /// route at the design leg, deferring the reply through the probe when
    /// new pipelines are involved. Single-leg: the pre-two-deck live apply.
    ///
    /// §5.10 `base_rev` compare-and-swap: evaluated here on the render
    /// thread (the single writer of design state), so a read-splice-write
    /// caller can never silently clobber a concurrent edit — the reject is a
    /// prescriptive one-turn recovery instead.
    pub fn scene_load_rpc(
        &mut self,
        raw: String,
        base_rev: Option<u64>,
        actor: Actor,
        reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    ) {
        if let Some(base) = base_rev {
            let current = self.changes.rev();
            if base != current {
                let _ = reply.send(Err(format!(
                    "design moved to rev {current} since your read (base_rev {base}); \
                     re-read and retry"
                )));
                return;
            }
        }
        if self.two_leg {
            self.apply_design_scene(raw, "scene", actor, Some(reply));
        } else {
            let res = self
                .apply_scene_json(&raw)
                .map(|_| {
                    let rev = self.changes.record(
                        &self.bus,
                        actor.as_str(),
                        "layers",
                        "scene applied (single-leg)",
                    );
                    serde_json::json!({ "ok": true, "epoch": self.changes.epoch(), "rev": rev })
                })
                .map_err(|e| format!("{e:#}"));
            let _ = reply.send(res);
        }
    }

    /// §5.6 — apply a scene to the **design** leg, gating any pipelines new
    /// to the cache behind the pre-flight probe (whatever the entry path:
    /// `scene.load`, watcher reloads, the autosave restore). On red the
    /// previous design plan stays; on green/yellow the plan swaps in
    /// ([`Core::finish_design_apply`]).
    fn apply_design_scene(
        &mut self,
        raw: String,
        target_label: &str,
        actor: Actor,
        reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
    ) {
        let started = Instant::now();
        if self.gpu.is_none() || self.design.is_none() {
            let msg = "engine not ready (no GPU/design leg yet)".to_string();
            self.fail_design_apply(target_label, actor, started, msg, reply);
            return;
        }
        let scene = match SceneFile::parse(&raw) {
            Ok(s) => s,
            Err(e) => {
                self.fail_design_apply(target_label, actor, started, format!("{e:#}"), reply);
                return;
            }
        };

        // Pre-analysis: which pipelines would this scene pull in that the
        // cache hasn't cleared? Those are the ones the probe must clear first.
        let new = match self.analyze_new_pipelines(&scene) {
            Ok(s) => s,
            Err(e) => {
                self.fail_design_apply(target_label, actor, started, format!("{e:#}"), reply);
                return;
            }
        };

        // This edit only needs what an in-flight apply is already clearing
        // (a dial turned during the probe): keep that work, retarget it, or
        // every dial tick would restart the probe.
        let keys: Vec<&str> = new.iter().map(|n| n.key.as_str()).collect();
        if !new.is_empty() {
            if let Some(pending) = self.pending_apply.as_mut().filter(|p| p.covers(&keys)) {
                if let Some(r) = std::mem::replace(&mut pending.reply, reply) {
                    let _ = r.send(Err("superseded by a newer design apply".into()));
                }
                pending.scene = scene;
                pending.raw = raw;
                pending.target_label = target_label.to_string();
                pending.actor = actor;
                pending.started = started;
                return;
            }
        }

        // A newer apply supersedes one in flight (latest wins, matching the
        // pending-promote rule). Without this, a scene with nothing new would
        // swap in now and the older one land on top of it later.
        if let Some(old) = self.pending_apply.take() {
            log::info!("design apply superseded in flight ({})", old.target_label);
            if let Some(r) = old.reply {
                let _ = r.send(Err("superseded by a newer design apply".into()));
            }
        }

        if new.is_empty() {
            let report = self.known_verdict_report(&scene);
            self.finish_design_apply(scene, raw, target_label, actor, reply, report, started);
            return;
        }

        log::info!(
            "preparing {} new pipeline(s) before they enter the design leg",
            new.len()
        );
        let mut waiting: std::collections::HashSet<String> =
            new.iter().map(|n| n.key.clone()).collect();
        let needs_test = new.iter().any(|n| self.passing_verdict(&n.key).is_none());
        let precompiler = self.precompiler();
        for n in &new {
            precompiler.submit(&n.key, &n.wgsl);
        }
        // The calibration shader, submitted when the precompiler started.
        let null_ready = self
            .gpu
            .as_ref()
            .is_some_and(|g| g.pipeline_cache.contains_key(PROBE_NULL_KEY));
        if needs_test && self.probe_overhead_ms.is_none() && !null_ready {
            waiting.insert(PROBE_NULL_KEY.to_string());
        }
        self.pending_apply = Some(PendingDesignApply {
            scene,
            raw,
            target_label: target_label.to_string(),
            actor,
            reply,
            started,
            stage: ApplyStage::Compiling { new, waiting, error: None },
        });
    }

    fn fail_design_apply(
        &self,
        target_label: &str,
        actor: Actor,
        started: Instant,
        msg: String,
        reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
    ) {
        log::error!("rejecting design update ({target_label}): {msg}");
        self.bus.emit_hot_reload(HotReloadEvent {
            target: target_label.into(),
            ok: false,
            elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
            message: Some(msg.clone()),
            probe: None,
            epoch: self.changes.epoch(),
            rev: self.changes.rev(),
            actor: actor.as_str().into(),
        });
        if let Some(r) = reply {
            let _ = r.send(Err(msg));
        }
    }

    fn precompiler(&mut self) -> &Precompiler {
        self.precompiler.get_or_insert_with(|| {
            let p = Precompiler::spawn();
            p.submit(PROBE_NULL_KEY, &probe::probe_null_source());
            p
        })
    }

    /// The saved prediction for a pipeline, if it still passes the operator's
    /// thresholds. A failing one is re-measured, never refused from memory.
    fn passing_verdict(&self, key: &str) -> Option<f32> {
        let predicted = self.verdicts.as_ref()?.predicted_ms(key)?;
        (self.probe_thresholds.band(predicted) != Band::Red).then_some(predicted)
    }

    /// Saved verdicts for the pipelines `scene` brings into the design leg, so
    /// a yellow shader is still flagged and an agent still hears the number
    /// when no probe ran. No thumbnail: nothing rendered.
    fn known_verdict_report(&self, scene: &SceneFile) -> Option<ProbeReport> {
        let bound: std::collections::HashSet<&str> = self
            .design
            .as_ref()
            .and_then(|d| d.plan.as_ref())
            .map(|p| p.pipeline_keys().collect())
            .unwrap_or_default();
        let mut verdicts: Vec<probe::KeyVerdict> = Vec::new();
        for layer in scene.layers_and_stages() {
            let Ok(def) = resolve_effect_def(&layer, &self.registry) else {
                continue;
            };
            let EffectKind::User { pipeline_key, .. } = &def.kind else {
                continue;
            };
            if bound.contains(pipeline_key.as_str()) || verdicts.iter().any(|v| v.key == *pipeline_key) {
                continue;
            }
            if let Some(predicted) = self.passing_verdict(pipeline_key) {
                verdicts.push(probe::KeyVerdict {
                    key: pipeline_key.clone(),
                    label: def.name.clone(),
                    predicted_p95_ms: predicted,
                    band: self.probe_thresholds.band(predicted).as_str().to_string(),
                    thumbnail_b64: None,
                    prepare_ms: None,
                    prepare_tiles: None,
                    prepare_ns_per_px: None,
                });
            }
        }
        let worst = verdicts
            .iter()
            .max_by(|x, y| x.predicted_p95_ms.total_cmp(&y.predicted_p95_ms))?;
        Some(ProbeReport {
            compiled: true,
            predicted_p95_ms: worst.predicted_p95_ms,
            band: self.probe_thresholds.band(worst.predicted_p95_ms).as_str().to_string(),
            thumbnail_b64: None,
            verdicts: verdicts.clone(),
        })
    }

    /// Compile on the real device a shader the shadow device has prepared.
    /// Stored under `cache_key`.
    fn compile_prepared(&mut self, cache_key: &str, key: &str, wgsl: &crate::gpu::EffectSource) -> Result<()> {
        let gpu = self.gpu.as_mut().context("no GPU")?;
        let t0 = Instant::now();
        let pipeline = gpu.compile_user_pipeline(key, wgsl)?;
        gpu.pipeline_cache.insert(cache_key.to_string(), pipeline);
        if t0.elapsed() > COLD_COMPILE_WARN {
            log::warn!(
                "pipeline {key} took {:.1} ms on the render thread: the precompile missed the shader cache",
                t0.elapsed().as_secs_f32() * 1000.0
            );
        }
        Ok(())
    }

    /// Move a pipeline that passed its test to its real key: now it's cleared.
    fn clear_pipeline(&mut self, cache_key: &str, key: &str) {
        if let Some(gpu) = self.gpu.as_mut() {
            if let Some(pipeline) = gpu.pipeline_cache.remove(cache_key) {
                gpu.pipeline_cache.insert(key.to_string(), pipeline);
            }
        }
    }

    /// Which user pipelines would `scene` need that the cache doesn't hold,
    /// plus a pessimistic probe payload for each.
    fn analyze_new_pipelines(&self, scene: &SceneFile) -> Result<Vec<NewPipeline>> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(Vec::new());
        };
        let mut out: Vec<NewPipeline> = Vec::new();
        for layer in scene.layers_and_stages() {
            let def = resolve_effect_def(&layer, &self.registry)?;
            let EffectKind::User { pipeline_key, wgsl, .. } = &def.kind else {
                continue;
            };
            if gpu.pipeline_cache.contains_key(pipeline_key)
                || out.iter().any(|n| n.key == *pipeline_key)
            {
                continue;
            }
            // Probe with the layer's first resolved region — cost scales
            // with pixel count, not with which mask gates the fragments.
            let slices = resolve_selector(&layer.select, &self.pack)?;
            let params = self
                .pessimistic_params(&def, &layer.params, Some(&layer.id), &slices)
                .map_err(|e| anyhow::anyhow!("layer {:?}: {e:#}", layer.id))?;
            out.push(NewPipeline {
                key: pipeline_key.clone(),
                wgsl: wgsl.clone(),
                label: def.name.clone(),
                params,
                memory: def.memory_shape,
            });
        }
        Ok(out)
    }

    /// §5.6 probe amendments: audio pinned to 1.0, scalars at descriptor max
    /// where declared, a layer's own overrides otherwise.
    fn pessimistic_params(
        &self,
        def: &crate::effects::EffectDef,
        params: &serde_json::Value,
        layer_id: Option<&str>,
        slices: &[u32],
    ) -> Result<LayerParamsGpu> {
        let resolved = crate::effects::LayerEffect::from_params(def.clone(), params)?;
        // In declaration order (parallel to the shader's params_f slots).
        let scalar_inputs: Vec<(&str, Option<f32>)> = def
            .inputs
            .iter()
            .filter_map(|i| match i {
                InputSlot::Scalar { name, meta, .. } => Some((name.as_str(), meta.max)),
                _ => None,
            })
            .collect();
        let scalars: Vec<f32> = resolved
            .scalars
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let input = scalar_inputs.get(i);
                probe::pessimistic_scalar(
                    s,
                    input.and_then(|(_, max)| *max),
                    layer_id
                        .zip(input)
                        .and_then(|(id, (name, _))| self.design_overrides.get(id, name)),
                    // Probing gates the *design* leg — its knobs apply.
                    &self.design_sliders,
                )
            })
            .collect();
        let slice = slices.first().copied().unwrap_or(0);
        let geom = self
            .pack
            .geoms
            .get(slice as usize)
            .copied()
            .unwrap_or(crate::pack::RegionGeom {
                centroid_uv: [0.5, 0.5],
                bbox_uv: [0.0, 0.0, 1.0, 1.0],
                source_box_uv: None,
                support_uv: crate::pack::FULL_UV,
            });
        let identity = RegionIdentity {
            region_seed: 0.5,
            region_index: 0,
            region_count: slices.len().max(1) as u32,
            centroid_uv: geom.centroid_uv,
            bbox_uv: geom.bbox_uv,
        };
        let params = LayerParamsGpu::build(slice, 0, &identity, &scalars, &resolved.colors);
        // Price the clip reads: unbound, `sample_image` returns before its
        // texture read and a clip effect's cue would read falsely cheap.
        let takes_clip = def.inputs.iter().any(|i| matches!(i, InputSlot::Image { .. }));
        Ok(if takes_clip { params.with_image([0.0, 0.0, 1.0, 1.0], ImageEncoding::Rgba) } else { params })
    }

    /// Finished background compiles: hand them to whoever waits on them.
    fn drain_precompiler(&mut self) {
        let Some(done) = self.precompiler.as_ref().map(Precompiler::poll) else {
            return;
        };
        for compiled in done {
            self.feeds.shader_compiled(&compiled.key, compiled.error.as_deref());
            if compiled.key == PROBE_NULL_KEY {
                if let Err(e) = self.compile_prepared(PROBE_NULL_KEY, PROBE_NULL_KEY, &probe::probe_null_source()) {
                    log::warn!("probe calibration shader failed to compile: {e:#}");
                }
            }
            if let Some(PendingDesignApply {
                stage: ApplyStage::Compiling { waiting, error, .. },
                ..
            }) = self.pending_apply.as_mut()
            {
                waiting.remove(&compiled.key);
                if error.is_none() {
                    error.clone_from(&compiled.error);
                }
            }
            if self.warm.compiling.as_ref().is_some_and(|i| i.key == compiled.key) {
                let item = self.warm.compiling.take().expect("checked");
                self.warm_compiled(item, compiled.error);
            }
        }
    }

    /// A pending apply's compile finished: compile on the real device (now
    /// about 0.5 ms each), then test what has no saved verdict.
    fn start_design_probe(&mut self, mut pending: PendingDesignApply, new: Vec<NewPipeline>) {
        let mut items: Vec<ProbeItemSpec> = Vec::new();
        for n in new {
            let known = self.passing_verdict(&n.key).is_some();
            let cache_key = if known {
                n.key.clone()
            } else {
                format!("{APPLY_HOLD_PREFIX}{}", n.key)
            };
            if let Err(e) = self.compile_prepared(&cache_key, &n.key, &n.wgsl) {
                self.gc_pipelines();
                self.fail_design_apply(&pending.target_label, pending.actor, pending.started, format!("{e:#}"), pending.reply);
                return;
            }
            if !known {
                items.push(ProbeItemSpec {
                    key: n.key,
                    cache_key,
                    label: n.label,
                    layer_params: n.params,
                    thumbnail: true,
                    memory: n.memory,
                });
            }
        }
        if items.is_empty() {
            let report = self.known_verdict_report(&pending.scene);
            self.finish_design_apply(
                pending.scene,
                pending.raw,
                &pending.target_label,
                pending.actor,
                pending.reply,
                report,
                pending.started,
            );
            return;
        }
        let gpu = self.gpu.as_ref().expect("two-leg apply has a GPU");
        let calibrate =
            self.probe_overhead_ms.is_none() && gpu.pipeline_cache.contains_key(PROBE_NULL_KEY);
        log::info!(
            "probing {} new pipeline(s) before they enter the design leg{}",
            items.len(),
            if calibrate { " (with overhead calibration)" } else { "" }
        );
        pending.stage = ApplyStage::Probing(ProbeSession::new(
            gpu,
            gpu.composite_width,
            gpu.composite_height,
            items,
            calibrate,
            self.probe_overhead_ms.unwrap_or(0.0),
        ));
        self.pending_apply = Some(pending);
    }

    /// Drive the in-flight probe a few ms forward (called once per frame
    /// from [`Core::poll_inbound`], sequencing probe frames between live
    /// frames). On completion: red refuses the apply, green/yellow swaps
    /// the plan into design with the verdict attached to `hot_reload`.
    fn step_probe(&mut self) {
        self.drain_precompiler();
        let Some(mut pending) = self.pending_apply.take() else {
            self.step_warm();
            return;
        };
        let session = match &mut pending.stage {
            ApplyStage::Compiling { waiting, error, .. } => {
                if let Some(msg) = error.take() {
                    self.fail_design_apply(&pending.target_label, pending.actor, pending.started, msg, pending.reply);
                    return;
                }
                if !waiting.is_empty() {
                    self.pending_apply = Some(pending);
                    return;
                }
                let new = match &mut pending.stage {
                    ApplyStage::Compiling { new, .. } => std::mem::take(new),
                    ApplyStage::Probing(_) => unreachable!("matched above"),
                };
                self.start_design_probe(pending, new);
                return;
            }
            ApplyStage::Probing(session) => session,
        };
        let Some(gpu) = self.gpu.as_ref() else {
            self.pending_apply = Some(pending);
            return;
        };
        if !session.step(gpu, self.gpu_timer.as_mut(), probe::STEP_BUDGET) {
            self.pending_apply = Some(pending);
            return;
        }
        let ApplyStage::Probing(session) = pending.stage else {
            unreachable!("matched above");
        };
        let held: Vec<(String, String)> = session
            .probed()
            .map(|(key, hold)| (key.to_string(), hold.to_string()))
            .collect();

        let result = session.finalize(self.probe_overhead_ms, &self.probe_thresholds);
        if let Some(overhead) = result.measured_overhead_ms {
            log::info!("probe overhead calibrated: {:.3} ms fixed floor per frame", overhead);
            self.probe_overhead_ms = Some(overhead);
        }
        let worst = result
            .verdicts
            .iter()
            .max_by(|a, b| {
                a.predicted_p95_ms
                    .partial_cmp(&b.predicted_p95_ms)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        let report = ProbeReport {
            compiled: true,
            predicted_p95_ms: result.worst_predicted_ms,
            band: result.worst_band.as_str().to_string(),
            thumbnail_b64: worst.and_then(|v| v.thumbnail_b64.clone()),
            verdicts: result.verdicts.clone(),
        };

        self.note_prepare_costs(&result);
        // shader-memory P2: a bake over 1 s of GPU is refused like a red effect.
        let heavy_bake = result
            .verdicts
            .iter()
            .find(|v| v.prepare_ms.is_some_and(|ms| ms as f64 > crate::prepare::REFUSE_MS));
        if let Some(v) = heavy_bake {
            let msg = format!(
                "too heavy to load: {}'s `fn prepare` would take ≈ {:.0} ms of GPU over the canvas, past the {:.0} ms \
                 limit: a bake this heavy belongs offline (bake it into a conditioning map, or make prepare cheaper)",
                v.label,
                v.prepare_ms.unwrap_or(0.0),
                crate::prepare::REFUSE_MS
            );
            log::error!("{msg}");
            self.emit_hot(
                &pending.target_label,
                false,
                pending.started.elapsed().as_secs_f32() * 1000.0,
                Some(msg.clone()),
                Some(report),
                pending.actor,
            );
            if let Some(r) = pending.reply {
                let _ = r.send(Err(msg));
            }
            self.gc_pipelines();
            return;
        }
        if result.worst_band == Band::Red {
            let msg = format!(
                "too heavy to load: predicted {:.1} ms per frame alone, over the {:.1} ms limit",
                result.worst_predicted_ms,
                self.probe_thresholds.limit_ms()
            );
            log::error!("{msg}");
            self.emit_hot(
                &pending.target_label,
                false,
                pending.started.elapsed().as_secs_f32() * 1000.0,
                Some(msg.clone()),
                Some(report),
                pending.actor,
            );
            if let Some(r) = pending.reply {
                let _ = r.send(Err(msg));
            }
            // Drop the refused pipelines (nothing references them).
            self.gc_pipelines();
            return;
        }

        if result.worst_band == Band::Orange {
            log::warn!(
                "probe: heavy ({:.1} ms predicted) — swapping into design, flagged",
                result.worst_predicted_ms
            );
        }
        for (key, hold) in &held {
            self.clear_pipeline(hold, key);
        }
        self.record_verdicts(&result);
        self.finish_design_apply(
            pending.scene,
            pending.raw,
            &pending.target_label,
            pending.actor,
            pending.reply,
            Some(report),
            pending.started,
        );
    }

    /// Queue every effect in the catalog that isn't cleared yet, so a click on
    /// it swaps in the next frame instead of waiting on a compile and a probe.
    fn warm_enqueue(&mut self) {
        if !self.two_leg || self.effect_warm == EffectWarm::Off {
            return;
        }
        self.warm.queue.clear();
        self.warm.untested.clear();
        self.warm.session = None;
        let mut defs: Vec<_> = self.registry.user_effects().cloned().collect();
        defs.sort_by(|a, b| a.name.cmp(&b.name));
        let Some(gpu) = self.gpu.as_ref() else { return };
        let mut queue = std::collections::VecDeque::new();
        for def in defs {
            let EffectKind::User { pipeline_key, wgsl, .. } = &def.kind else {
                continue;
            };
            if gpu.pipeline_cache.contains_key(pipeline_key) {
                continue;
            }
            match self.pessimistic_params(&def, &serde_json::Value::Null, None, &[0]) {
                Ok(params) => queue.push_back(WarmItem {
                    key: pipeline_key.clone(),
                    label: def.name.clone(),
                    wgsl: wgsl.clone(),
                    params,
                    memory: def.memory_shape,
                }),
                Err(e) => log::warn!("not preparing effect {:?}: {e:#}", def.name),
            }
        }
        self.warm.queue = queue;
        self.gc_pipelines();
    }

    /// One slice of warm-up, when no apply is in flight. Compiles run in the
    /// background whatever the output is doing; test frames only run per
    /// [`EffectWarm`].
    fn step_warm(&mut self) {
        if self.warm.compiling.is_none() {
            let next = self.warm.queue.pop_front();
            if let Some(item) = next {
                self.precompiler().submit(&item.key, &item.wgsl);
                self.warm.compiling = Some(item);
            }
        }
        let may_test = match self.effect_warm {
            EffectWarm::Off => false,
            EffectWarm::WhileOutputOff => self.occluded,
            EffectWarm::Always => true,
        };
        if !may_test {
            return;
        }
        if self.warm.session.is_none() {
            // Every test gets a fresh floor: this result is saved for good, so
            // it must be measured against the machine's load right now.
            let Some(gpu) = self.gpu.as_ref() else { return };
            if !gpu.pipeline_cache.contains_key(PROBE_NULL_KEY) {
                return;
            }
            let Some(item) = self.warm.untested.pop_front() else { return };
            let spec = ProbeItemSpec {
                cache_key: format!("{WARM_HOLD_PREFIX}{}", item.key),
                key: item.key,
                label: item.label,
                layer_params: item.params,
                thumbnail: false,
                memory: item.memory,
            };
            self.warm.session = Some(ProbeSession::new(
                gpu,
                gpu.composite_width,
                gpu.composite_height,
                vec![spec],
                true,
                0.0,
            ));
        }
        self.perf.note_probe_step();
        let Some(gpu) = self.gpu.as_ref() else { return };
        let session = self.warm.session.as_mut().expect("just set");
        if !session.step(gpu, self.gpu_timer.as_mut(), probe::WARM_STEP_BUDGET) {
            return;
        }
        let session = self.warm.session.take().expect("just stepped");
        let held: Vec<(String, String)> = session
            .probed()
            .map(|(key, hold)| (key.to_string(), hold.to_string()))
            .collect();
        let result = session.finalize(self.probe_overhead_ms, &self.probe_thresholds);
        if let Some(overhead) = result.measured_overhead_ms {
            let quietest = self.probe_overhead_ms.map_or(overhead, |o| o.min(overhead));
            self.probe_overhead_ms = Some(quietest);
        }
        self.note_prepare_costs(&result);
        if result.worst_band == Band::Red {
            // Stays uncleared: a click re-measures and refuses with the reason.
            log::warn!("effect prepared but too heavy ({:.1} ms predicted)", result.worst_predicted_ms);
            self.gc_pipelines();
            return;
        }
        for (key, hold) in &held {
            self.clear_pipeline(hold, key);
        }
        self.record_verdicts(&result);
    }

    /// shader-memory P2: what the probe measured of each `fn prepare` sizes that
    /// shader's bake tiles (and refuses a too-heavy bake before its first tile).
    fn note_prepare_costs(&self, result: &probe::SessionResult) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        for v in &result.verdicts {
            if let Some(ns) = v.prepare_ns_per_px {
                gpu.bakes.note_cost(&v.key, ns);
            }
        }
    }

    /// Save a passed session's results, each shader's cost apart from the
    /// floor it was measured against (see [`VerdictStore`]).
    fn record_verdicts(&mut self, result: &probe::SessionResult) {
        let Some(floor) = result.measured_overhead_ms.or(self.probe_overhead_ms) else {
            return;
        };
        if let Some(store) = self.verdicts.as_mut() {
            store.record(
                floor,
                // Catalog effects only: inline shaders change with every edit,
                // so their rows would pile up and never be read again.
                result
                    .verdicts
                    .iter()
                    .filter(|v| v.key.starts_with("file:"))
                    .map(|v| (v.key.clone(), (v.predicted_p95_ms - floor).max(0.0))),
            );
        }
    }

    /// A warm-up compile finished on the shadow device.
    fn warm_compiled(&mut self, item: WarmItem, error: Option<String>) {
        if let Some(msg) = error {
            log::warn!("effect {:?} doesn't compile: {msg}", item.label);
            return;
        }
        let known = self.passing_verdict(&item.key).is_some();
        let cache_key = if known {
            item.key.clone()
        } else {
            format!("{WARM_HOLD_PREFIX}{}", item.key)
        };
        if let Err(e) = self.compile_prepared(&cache_key, &item.key, &item.wgsl) {
            log::warn!("effect {:?} doesn't compile: {e:#}", item.label);
            return;
        }
        if !known {
            self.warm.untested.push_back(item);
        }
    }

    /// Build + swap a probe-cleared (or pipeline-neutral) scene into the
    /// design leg. Live is untouched by construction. §5.10: records the
    /// mutation in the change ring, mirrors agent-authored scenes to
    /// `.wzrd/scene_agent_latest.json`, and stamps reply + hot_reload with
    /// `{epoch, rev, actor}`.
    #[allow(clippy::too_many_arguments)]
    fn finish_design_apply(
        &mut self,
        scene: SceneFile,
        raw: String,
        target_label: &str,
        actor: Actor,
        reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
        probe_report: Option<ProbeReport>,
        started: Instant,
    ) {
        let build = {
            let Self {
                gpu,
                pack,
                registry,
                scene_path,
                design,
                clip_fade,
                ..
            } = self;
            let gpu = gpu.as_mut().expect("apply_design_scene checked gpu");
            // Same leg: clips the old design plan plays carry straight over
            // — an edit never reopens, blanks or jumps them — and a clip it
            // changes fades over the clip-fade master.
            let carry = design.as_ref().and_then(|d| d.plan.as_ref()).map_or(Carry::Fresh, Carry::Replace);
            let dir = scene_dir(scene_path);
            PassPlan::build(gpu, pack, &scene, registry, dir, carry).map(|mut plan| {
                if let Some(prev) = design.as_mut().and_then(|d| d.plan.as_mut()) {
                    plan.begin_clip_fades(gpu, pack, registry, dir, prev, clip_fade.spec());
                }
                plan
            })
        };
        match build {
            Ok(plan) => {
                log::info!(
                    "design plan built ({} layer passes)",
                    plan.layer_passes.len()
                );
                let warnings = plan.warnings.clone();
                for w in &warnings {
                    log::warn!("{w}");
                }
                let n_layers = scene.layers.len();
                let design = self.design.as_mut().expect("two-leg checked");
                design.scene = scene;
                design.plan = Some(plan);
                design.raw = raw.clone();
                design.autosave_dirty_at = Some(Instant::now());
                // The design leg's clock follows the design scene's tempo
                // (§5.6 full-control-switch: live tempo is untouched until
                // promote).
                self.design_transport
                    .set_bpm(design.scene.transport.bpm);
                self.scene_state.set(raw.clone());
                self.gc_pipelines();

                // §5.10 change ring — method→facet is static: effect-target
                // applies land as `effects`, everything else as `layers`.
                let facet = if target_label.starts_with("effect") {
                    "effects"
                } else {
                    "layers"
                };
                let summary = format!("{target_label} applied ({n_layers} layers)");
                let rev = self
                    .changes
                    .record(&self.bus, actor.as_str(), facet, summary);

                // §5.10 persistence — the agent never decides when to save:
                // every successful agent-actor design apply mirrors to
                // `.wzrd/scene_agent_latest.json`; promotion to scene.json
                // stays a manual operator act.
                if actor == Actor::Agent {
                    if let Err(e) = write_agent_mirror(&self.scene_path, &raw) {
                        log::warn!("agent scene mirror write failed: {e:#}");
                    }
                }

                let probe_json = probe_report
                    .as_ref()
                    .map(|p| serde_json::to_value(p).expect("probe report"));
                self.emit_hot(
                    target_label,
                    true,
                    started.elapsed().as_secs_f32() * 1000.0,
                    (!warnings.is_empty()).then(|| warnings.join("; ")),
                    probe_report,
                    actor,
                );
                if let Some(r) = reply {
                    let mut body = serde_json::json!({
                        "ok": true,
                        "leg": "design",
                        "probe": probe_json,
                        "epoch": self.changes.epoch(),
                        "rev": rev,
                    });
                    // C5 — a clip that failed to open doesn't fail the apply
                    // (that layer draws nothing); the caller still hears.
                    if !warnings.is_empty() {
                        body["warnings"] = serde_json::json!(warnings);
                    }
                    let _ = r.send(Ok(body));
                }
            }
            Err(e) => {
                let msg = format!("{e:#}");
                log::error!("rejecting design update ({target_label}): {msg}");
                self.gc_pipelines();
                self.emit_hot(
                    target_label,
                    false,
                    started.elapsed().as_secs_f32() * 1000.0,
                    Some(msg.clone()),
                    probe_report,
                    actor,
                );
                if let Some(r) = reply {
                    let _ = r.send(Err(msg));
                }
            }
        }
    }

    /// shader-memory P0: an upserted body's parse, for the rescan that loads it.
    pub fn prime_effect_source(&mut self, wgsl: std::sync::Arc<crate::gpu::EffectSource>) {
        self.registry.prime(wgsl);
    }

    /// §5.10 — re-apply the design scene after an `effect.upsert` so the new
    /// pipeline is probed and the RPC reply carries the verdict (parity with
    /// `scene.load`). When the design scene doesn't reference the effect,
    /// the apply is pipeline-neutral and the reply returns immediately —
    /// bind the effect to get a probe + thumbnail.
    pub fn after_effect_upsert(
        &mut self,
        name: &str,
        actor: Actor,
        reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    ) {
        let changed = self.registry.rescan_disk();
        log::info!("effect {name:?} upserted via RPC ({} pipeline(s) new)", changed.len());
        if self.two_leg {
            let raw = self
                .design
                .as_ref()
                .map(|d| d.raw.clone())
                .or_else(|| self.scene_state.get());
            match raw {
                Some(raw) => {
                    self.apply_design_scene(raw, &format!("effect:{name}"), actor, Some(reply))
                }
                None => {
                    let _ = reply.send(Err("no design scene to re-apply".into()));
                }
            }
        } else {
            let res = self
                .rebuild_plan()
                .map(|_| {
                    let rev = self.changes.record(
                        &self.bus,
                        actor.as_str(),
                        "effects",
                        format!("effect {name:?} upserted"),
                    );
                    serde_json::json!({ "ok": true, "name": name, "epoch": self.changes.epoch(), "rev": rev })
                })
                .map_err(|e| format!("{e:#}"));
            let _ = reply.send(res);
        }
    }

    /// §5.10 — post-`effect.remove` bookkeeping: rescan + change-ring entry.
    /// The in-memory registry keeps the last-good definition until restart
    /// (existing semantics), so scenes referencing it keep building.
    pub fn after_effect_remove(
        &mut self,
        name: &str,
        actor: Actor,
        reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    ) {
        let _ = self.registry.rescan_disk();
        let rev = self.changes.record(
            &self.bus,
            actor.as_str(),
            "effects",
            format!("effect {name:?} removed from disk"),
        );
        let _ = reply.send(Ok(serde_json::json!({
            "ok": true,
            "name": name,
            "epoch": self.changes.epoch(),
            "rev": rev,
        })));
    }

    /// Post-`effect.rename` bookkeeping: rescan (the old name drops out of
    /// the catalog but stays resolvable, so a scene still naming it keeps
    /// building until the caller rewrites its layers) + change-ring entry.
    pub fn after_effect_rename(
        &mut self,
        from: &str,
        to: &str,
        actor: Actor,
        reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    ) {
        let _ = self.registry.rescan_disk();
        let rev = self.changes.record(
            &self.bus,
            actor.as_str(),
            "effects",
            format!("effect {from:?} renamed to {to:?}"),
        );
        let _ = reply.send(Ok(serde_json::json!({
            "ok": true,
            "from": from,
            "to": to,
            "epoch": self.changes.epoch(),
            "rev": rev,
        })));
    }

    /// The effect is in the catalog (built-in, or a project effect on disk).
    pub fn effect_listed(&self, name: &str) -> bool {
        self.registry.is_listed(name)
    }

    /// `effect.thumbnail` — render one layer of the design leg (the
    /// headless single leg otherwise) alone with its current params, crop to
    /// the regions it lights and save the JPEG as its project effect's
    /// `preview.jpg`. Raw light only: no surface photo, no masters, no warp.
    pub fn cmd_effect_thumbnail(&mut self, layer: &str, width: Option<u32>) -> Result<serde_json::Value> {
        let gpu = self.gpu.as_ref().context("no GPU context")?;
        let (scene, plan) = match self.design.as_ref() {
            Some(d) => (&d.scene, d.plan.as_ref()),
            None => (&self.scene, self.plan.as_ref()),
        };
        let spec = scene
            .layers
            .iter()
            .find(|b| b.id == layer)
            .with_context(|| format!("no layer {layer:?} in the design scene"))?;
        let crate::scene::EffectRef::Named(name) = &spec.effect else {
            anyhow::bail!("layer {layer:?} runs an inline effect — only project effects keep a thumbnail");
        };
        let dir = self
            .effects_dir
            .as_ref()
            .context("no effects directory bound")?
            .join(name);
        if !dir.join("shader.wgsl").is_file() {
            anyhow::bail!("{name:?} is not a project effect");
        }
        let plan = plan.context("the design leg has no plan yet")?;
        let (texture, rect) = plan
            .render_layer_alone(gpu, layer)
            .with_context(|| format!("layer {layer:?} draws nothing right now (muted, faded out or picked out)"))?;
        let (jpeg, w, h) = crate::probe::read_jpeg(gpu, &texture, rect, width.unwrap_or(320).clamp(32, 1024))
            .context("thumbnail readback failed")?;
        let path = dir.join("preview.jpg");
        let tmp = dir.join("preview.jpg.tmp");
        std::fs::write(&tmp, &jpeg)?;
        std::fs::rename(&tmp, &path)?;
        Ok(serde_json::json!({
            "ok": true,
            "effect": name,
            "path": path.display().to_string(),
            "width": w,
            "height": h,
        }))
    }

    /// §5.13 `identity.setGroups` — merge the delta into the pack's identity
    /// sidecar, persist it, refresh the served `pack.info`, and re-resolve
    /// scene selectors against the new group membership.
    pub fn cmd_identity_set(
        &mut self,
        groups: Option<std::collections::BTreeMap<String, Option<Vec<String>>>>,
        labels: Option<std::collections::BTreeMap<String, Option<String>>>,
        edge_fade: Option<std::collections::BTreeMap<String, Option<f32>>>,
        group_edge_fade: Option<std::collections::BTreeMap<String, Option<f32>>>,
        actor: Actor,
    ) -> Result<serde_json::Value, String> {
        // An edge fade is not scene content: nothing to re-resolve or to
        // announce to the design leg. It only needs a bake.
        let identity_edit = groups.is_some() || labels.is_some();
        let members_changed = groups.is_some();
        // A scene naming a missing group fails to load, at the next boot too,
        // so dropping one still in use is refused rather than persisted.
        if let Some(delta) = &groups {
            let design = self.design.as_ref().map(|d| d.raw.clone());
            let live = self.live_scene_state.get();
            for (gid, _) in delta.iter().filter(|(_, m)| m.as_ref().map_or(true, |m| m.is_empty())) {
                let users: Vec<String> = [design.as_deref(), live.as_deref()]
                    .into_iter()
                    .flatten()
                    .flat_map(|raw| crate::scene::layers_naming_group(raw, gid))
                    .collect();
                if !users.is_empty() {
                    return Err(format!(
                        "group {gid:?} is still used by {}: aim those at another target first",
                        users.join(", ")
                    ));
                }
            }
        }
        let summary = self
            .pack
            .apply_identity_delta(groups, labels)
            .map_err(|e| format!("{e:#}"))?;
        // After the groups: a rename sets the new id's fade in one write.
        let fade_edit = edge_fade.is_some() || group_edge_fade.is_some();
        let fades = self.pack.apply_edge_fade_delta(edge_fade, group_edge_fade);
        if let Err(e) = self.pack.save_identity() {
            log::warn!("identity sidecar write failed: {e:#}");
        }
        let fades = fades.map_err(|e| format!("{e:#}"))?;
        let grouped_fades = !self.pack.identity.group_edge_fade.is_empty() || !self.pack.feather.group_slices.is_empty();
        if fade_edit || (members_changed && grouped_fades) {
            self.request_feather_bake();
        }
        if !identity_edit {
            log::info!("identity updated ({fades})");
            let info = PackInfo::from_pack(&self.pack);
            self.rpc_ctx.pack.set(info.clone());
            return Ok(serde_json::json!({
                "ok": true,
                "epoch": self.changes.epoch(),
                "rev": self.changes.rev(),
                "pack": serde_json::to_value(&info).expect("pack info"),
            }));
        }
        // Refresh the pack.info snapshot every client reads (§5.13:
        // "writes the sidecar and re-emits pack.info").
        let info = PackInfo::from_pack(&self.pack);
        self.rpc_ctx.pack.set(info.clone());
        let rev = self
            .changes
            .record(&self.bus, actor.as_str(), "regions", summary.clone());
        log::info!("identity updated ({summary})");

        // Group membership resolves at plan build — re-apply so layers
        // targeting a changed group track it. Pipeline-neutral (cache-hit),
        // so this is buffers/bind-groups only, no probe.
        if self.two_leg {
            if let Some(raw) = self.design.as_ref().map(|d| d.raw.clone()) {
                self.apply_design_scene(raw, "identity", actor, None);
            }
        } else {
            let _ = self.rebuild_plan();
        }
        Ok(serde_json::json!({
            "ok": true,
            "epoch": self.changes.epoch(),
            "rev": rev,
            "pack": serde_json::to_value(&info).expect("pack info"),
        }))
    }

    /// Bake the edge fades `identity.json` now asks for, off the render thread.
    /// One bake at a time: edits during a bake (a dragged slider) coalesce into
    /// one more when it lands.
    fn request_feather_bake(&mut self) {
        if self.feather_job.is_some() {
            self.feather_rebake = true;
            return;
        }
        let layout = self.pack.feather_layout();
        let changes = layout.changes(&self.pack.feather_baked, self.pack.region_count);
        self.feather_job = Some(crate::feather::spawn_bake(
            layout,
            changes,
            self.pack.mask_paths(),
            self.pack.atlas_width,
            self.pack.atlas_height,
        ));
    }

    /// A finished bake lands between frames, on both legs at once: an edge fade
    /// belongs to the surface, like alignment.
    fn poll_feather_bake(&mut self) {
        use crossbeam_channel::TryRecvError;
        let Some(job) = self.feather_job.as_ref() else { return };
        let done = match job.try_recv() {
            Ok(done) => Some(done),
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => None, // the bake logged why
        };
        self.feather_job = None;
        if let (Some(done), Some(gpu)) = (done, self.gpu.as_mut()) {
            let grew = crate::gpu::land_feather(gpu, &mut self.pack, done);
            let design = self.design.as_mut().and_then(|d| d.plan.as_mut());
            for plan in self.plan.iter_mut().chain(design) {
                plan.feather_landed(gpu, &self.pack, grew);
            }
            self.feeds.feather_landed(gpu, &self.pack, grew);
        }
        if std::mem::take(&mut self.feather_rebake) {
            self.request_feather_bake();
        }
    }

    /// Surface work that finished lands one texture layer per frame; when a texture
    /// swaps or grows, every plan on both legs and every feed re-points (an edge
    /// fade's path: the surface belongs to neither leg).
    fn poll_surface(&mut self) {
        let Some(gpu) = self.gpu.as_mut() else { return };
        if gpu.poll_surface() {
            self.surface_landed();
        }
    }

    fn surface_landed(&mut self) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let design = self.design.as_mut().and_then(|d| d.plan.as_mut());
        for plan in self.plan.iter_mut().chain(design) {
            plan.surface_landed(gpu);
        }
        self.feeds.surface_landed(gpu);
    }

    /// `<show>/conditioning/maps.json` changed: reload the set, and re-check the
    /// pack's photos + depth map (the hub rewrites the index right after a depth map
    /// lands). No plan rebuild: the loads land through [`Self::poll_surface`].
    fn reload_surface(&mut self) {
        let dir = scene_dir(&self.scene_path).to_path_buf();
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.ensure_conditioning(&dir, &self.pack);
            gpu.ensure_surface_bundle(&self.pack);
        }
    }

    /// Block until every surface load has landed (`render-core --still`).
    pub fn finish_surface_loads(&mut self) {
        let Some(gpu) = self.gpu.as_mut() else { return };
        if gpu.finish_surface() {
            self.surface_landed();
        }
    }

    /// Block until every bake the plans hold has landed (`render-core --still`, after
    /// [`Self::finish_surface_loads`]): the plans re-key on the surface that just
    /// landed, the bakes run to the end, and the plans take them. Returns the refused
    /// ones (P2), for a warning.
    pub fn finish_bakes(&mut self) -> Vec<String> {
        let Some(gpu) = self.gpu.as_ref() else { return Vec::new() };
        let design = self.design.as_mut().and_then(|d| d.plan.as_mut());
        let plans: Vec<&mut PassPlan> = self.plan.iter_mut().chain(design).collect();
        for plan in plans {
            plan.refresh_bakes(gpu);
        }
        self.feeds.refresh_bakes(gpu);
        let refused = gpu.bakes.finish(gpu);
        let design = self.design.as_mut().and_then(|d| d.plan.as_mut());
        for plan in self.plan.iter_mut().chain(design) {
            plan.refresh_bakes(gpu);
        }
        self.feeds.refresh_bakes(gpu);
        refused
    }

    /// §5.6 cross-leg pipeline GC: retain only pipelines referenced by
    /// *either* leg (plus built-ins, the calibration shader, and anything an
    /// in-flight probe is testing). Replaces the old evict-by-key — which,
    /// with two plans, could silently stop live layers drawing mid-show.
    pub(crate) fn gc_pipelines(&mut self) {
        let Self {
            gpu,
            plan,
            design,
            pending_apply,
            registry,
            warm,
            feeds,
            ..
        } = self;
        let Some(gpu) = gpu.as_mut() else { return };
        let mut keep: std::collections::HashSet<String> = std::collections::HashSet::new();
        feeds.keep_pipelines(&mut keep);
        keep.insert(crate::gpu::BUILTIN_PIPELINE_KEY.to_string());
        keep.insert(PROBE_NULL_KEY.to_string());
        if let Some(p) = plan.as_ref() {
            keep.extend(p.pipeline_keys().map(String::from));
        }
        if let Some(d) = design.as_ref() {
            if let Some(p) = d.plan.as_ref() {
                keep.extend(p.pipeline_keys().map(String::from));
            }
        }
        if let Some(PendingDesignApply { stage: ApplyStage::Probing(session), .. }) = pending_apply.as_ref() {
            keep.extend(session.keys().map(String::from));
        }
        // The catalog stays compiled, so clicking back to an effect is instant.
        // An edited effect's old version drops out here (its key is
        // content-derived), unless a leg still draws it.
        for def in registry.user_effects() {
            if let EffectKind::User { pipeline_key, .. } = &def.kind {
                keep.insert(pipeline_key.clone());
            }
        }
        if let Some(session) = warm.session.as_ref() {
            keep.extend(session.keys().map(String::from));
        }
        keep.extend(warm.untested.iter().map(|i| format!("{WARM_HOLD_PREFIX}{}", i.key)));
        let before = gpu.pipeline_cache.len();
        gpu.pipeline_cache.retain(|k, _| keep.contains(k));
        let dropped = before - gpu.pipeline_cache.len();
        if dropped > 0 {
            log::debug!("pipeline GC: dropped {dropped} unreferenced pipeline(s)");
        }
    }

    // ---------- feeds (`feeds.rs`) ----------

    /// `feed.cue`: its reply waits for the off-thread compile (`step_feed_cues`).
    pub fn cmd_feed_cue(&mut self, cue: feeds::Cue, reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>) {
        let _ = self.precompiler();
        let Self { feeds, gpu, pack, registry, precompiler, .. } = self;
        match (gpu.as_ref(), precompiler.as_ref()) {
            (Some(gpu), Some(precompiler)) => feeds.cue(cue, reply, gpu, pack, registry, precompiler),
            _ => {
                let _ = reply.send(Err("feed.cue: the engine has no GPU yet".to_string()));
            }
        }
    }

    pub fn cmd_feed_go(&mut self, go: feeds::Go) -> Result<serde_json::Value, String> {
        let bar = self.bar_time().floor().max(0.0) as u64;
        let Self { feeds, gpu, pack, registry, clip_fade, .. } = self;
        let Some(gpu) = gpu.as_mut() else {
            return Err("feed.go: the engine has no GPU yet".to_string());
        };
        feeds.go(go, bar, clip_fade.seconds(), gpu, pack, registry)
    }

    pub fn cmd_feed_get(&self) -> serde_json::Value {
        self.feeds.snapshot()
    }

    /// Finish a cue whose shaders are ready. At most one per frame.
    fn step_feed_cues(&mut self) {
        let Self { feeds, gpu, pack, registry, .. } = self;
        let Some(gpu) = gpu.as_mut() else { return };
        if feeds.step_cues(gpu, pack, registry) {
            self.gc_pipelines();
        }
    }

    // ---------- §5.6 promote / pull / preview source ----------

    /// Current **live** transport bar time (4 beats/bar, matching
    /// `FrameContext`) — promote quantizes to the crowd's musical time.
    fn bar_time(&self) -> f32 {
        (self.transport.beats() / 4.0) as f32
    }

    /// `promote {fade_ms, quantize}` — crossfade the projector to the design
    /// composite, then adopt design's plan into the live slot (pointer swap
    /// on ramp completion; design rebuilds in the background).
    pub fn cmd_promote(&mut self, fade_ms: f32, quantize: Quantize) -> Result<serde_json::Value, String> {
        if !self.two_leg {
            return Err("promote requires two-deck mode (engine started with a control surface)".into());
        }
        if self.design.as_ref().and_then(|d| d.plan.as_ref()).is_none() {
            return Err("design leg has no built plan to promote".into());
        }
        if matches!(self.promote, PromotePhase::Ramping { .. }) {
            return Err("a promote fade is already ramping — wait for it to complete".into());
        }
        // A pending (bar-quantized) promote is *replaced* by a newer one.
        let state = match quantize {
            Quantize::Now => {
                self.promote = PromotePhase::Ramping {
                    start: Instant::now(),
                    fade_ms,
                    gated: true,
                };
                "ramping"
            }
            Quantize::Bar => {
                self.promote = PromotePhase::Pending {
                    fade_ms,
                    armed_bar: self.bar_time().floor().max(0.0) as u64,
                };
                "pending"
            }
        };
        log::info!(
            "promote accepted: fade {} ms, quantize {:?} → {state}",
            fade_ms,
            quantize
        );
        self.emit_deck();
        Ok(serde_json::json!({ "ok": true, "state": state, "fade_ms": fade_ms }))
    }

    /// `pull` — hard-copy live's scene back into design (the explicit
    /// reverse). Cancels a pending promote and any in-flight probe apply
    /// (pull is the newest operator intent).
    pub fn cmd_pull(&mut self, actor: Actor) -> Result<serde_json::Value, String> {
        if !self.two_leg {
            return Err("pull requires two-deck mode".into());
        }
        if matches!(self.promote, PromotePhase::Ramping { .. }) {
            return Err("a promote fade is ramping — wait for it to complete".into());
        }
        self.promote = PromotePhase::Idle;
        if let Some(old) = self.pending_apply.take() {
            if let Some(r) = old.reply {
                let _ = r.send(Err("superseded by pull".into()));
            }
        }
        let raw = self
            .live_scene_state
            .get()
            .ok_or_else(|| "no live scene state".to_string())?;
        let live_scene = self.scene.clone();
        let plan = {
            let Self {
                gpu,
                pack,
                registry,
                scene_path,
                plan: live,
                ..
            } = self;
            let gpu = gpu.as_mut().ok_or_else(|| "engine not ready".to_string())?;
            let carry = live.as_ref().map_or(Carry::Fresh, Carry::Mirror);
            PassPlan::build(gpu, pack, &live_scene, registry, scene_dir(scene_path), carry)
                .map_err(|e| format!("{e:#}"))?
        };
        let design = self
            .design
            .as_mut()
            .ok_or_else(|| "design leg missing".to_string())?;
        design.scene = live_scene;
        design.plan = Some(plan);
        design.raw = raw.clone();
        design.autosave_dirty_at = Some(Instant::now());
        self.scene_state.set(raw);
        // §5.6 full-control-switch: pull copies the whole live control
        // state back too — design becomes an exact replica of the show.
        self.design_masters.copy_from(&self.masters);
        self.design_sliders.copy_from(&self.sliders);
        self.design_overrides.copy_from(&self.overrides);
        self.design_transport.sync_from(&self.transport);
        self.bus.emit_masters(MastersState {
            live: self.masters.snapshot(),
            design: self.design_masters.snapshot(),
            crossfade: self.crossfade.seconds(),
            clip_fade: self.clip_fade.seconds(),
            clip_fade_mode: self.clip_fade.mode(),
        });
        self.gc_pipelines();
        let rev = self.changes.record(
            &self.bus,
            actor.as_str(),
            "layers",
            "pull: design reset to the live scene",
        );
        log::info!("pull: design leg reset to the live scene (content + controls)");
        self.emit_deck();
        Ok(serde_json::json!({ "ok": true, "epoch": self.changes.epoch(), "rev": rev }))
    }

    /// `transport.set {bpm?, resync?, leg?}` — live tempo + downbeat. Tempo
    /// changes keep the beat grid continuous; `resync` puts a bar line at
    /// "now". `leg: None` hits both legs (the default — one room, one tempo),
    /// so a later promote doesn't snap the crowd's grid to a stale design
    /// clock. Not persisted: scene.json's `transport.bpm` stays the truth a
    /// cold boot reads, so the UI also writes the tapped tempo there.
    ///
    /// `sync` snaps the design clock onto live's (tempo + position). With
    /// both legs on the same speed master their clocks then stay identical,
    /// so a promote's clock adoption no longer jumps the wall's bar grid.
    /// `live.setParam`: rewire one scalar on the wall (the Live room's modulation
    /// editor). Unlike a pin this changes what the live scene *is*, so it shows in
    /// `scene.getState {leg: live}` and a PULL carries it; unlike `scene.load` it
    /// rebuilds nothing, so clips, picks and the frame rate don't notice.
    pub fn cmd_live_set_param(
        &mut self,
        layer: &str,
        param: &str,
        value: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        if !self.two_leg {
            return Err("live.setParam requires two-deck mode".into());
        }
        let scalar = crate::drivers::ScalarValue::parse(&value).map_err(|e| format!("{e:#}"))?;
        let raw = self.live_scene_state.get().ok_or("no live scene state")?;
        let mut doc: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let key = if doc.get("layers").is_some() { "layers" } else { "bindings" };
        let is_it = |b: &serde_json::Value| b.get("id").and_then(|i| i.as_str()) == Some(layer);
        let entry = doc
            .get_mut(key)
            .and_then(|l| l.as_array_mut())
            .and_then(|l| {
                l.iter_mut().find_map(|b| {
                    if is_it(b) {
                        return Some(b);
                    }
                    b.get_mut("stages")?.as_array_mut()?.iter_mut().find(|s| is_it(s))
                })
            })
            .ok_or_else(|| format!("no layer {layer:?} on the wall"))?;
        let plan = self.plan.as_mut().ok_or("no live plan")?;
        let mut warnings = Vec::new();
        if !plan.set_scalar(layer, param, &scalar, &self.pack, &mut warnings) {
            return Err(format!("layer {layer:?} has no scalar param {param:?}"));
        }
        set_param(entry, param, &value);
        let spec_params = self.scene.layers.iter_mut().find_map(|b| {
            if b.id == layer {
                return Some(&mut b.params);
            }
            b.stages.iter_mut().find(|s| s.id == layer).map(|s| &mut s.params)
        });
        if let Some(spec) = spec_params {
            if spec.is_null() {
                *spec = serde_json::json!({});
            }
            if let Some(params) = spec.as_object_mut() {
                params.insert(param.to_string(), value);
            }
        }
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
        self.live_scene_state.set(text);
        Ok(serde_json::json!({ "ok": true, "warnings": warnings }))
    }

    /// `live.load {json}` — the Live room's scene edit (a clip click, a stop):
    /// rebuild the **live** plan from this scene now, no TAKE. Same carry as a
    /// design edit (clips it keeps don't blink, a changed clip fades over the
    /// clip-fade master). Never compiles: a shader the cache hasn't cleared is
    /// refused with `needs_probe`, and the caller puts the same edit through the
    /// design leg's probe first, then retries. The wall's tempo is kept (the
    /// caller's copy of the live scene can trail a TAP). No MCP verb: the agent
    /// never touches live.
    pub fn cmd_live_load(&mut self, raw: String) -> Result<serde_json::Value, String> {
        if !self.two_leg {
            return Err("live.load requires two-deck mode".into());
        }
        if matches!(self.promote, PromotePhase::Ramping { .. }) {
            return Err("a TAKE fade is ramping — wait for it to complete".into());
        }
        let scene = SceneFile::parse(&raw).map_err(|e| format!("{e:#}"))?;
        let new = self.analyze_new_pipelines(&scene).map_err(|e| format!("{e:#}"))?;
        if !new.is_empty() {
            let names: Vec<&str> = new.iter().map(|n| n.label.as_str()).collect();
            return Err(format!("needs_probe: {} hasn't been tested yet", names.join(", ")));
        }
        let bpm = self.transport.bpm();
        let old = std::mem::replace(&mut self.scene, scene);
        if let Err(e) = self.rebuild_plan() {
            self.scene = old;
            self.transport.set_bpm(bpm);
            return Err(format!("{e:#}"));
        }
        self.transport.set_bpm(bpm);
        self.scene.transport.bpm = bpm;
        self.live_scene_state.set(raw);
        Ok(serde_json::json!({ "ok": true, "warnings": self.plan.as_ref().map(|p| p.warnings.clone()).unwrap_or_default() }))
    }

    /// `layer.clearMemory` (shader-memory M1c) — the layer's memory on one leg (`None`
    /// = live) goes to 0 the next frame it draws, and regrows; its slots too (K12). Runtime only: no scene
    /// write, no rev. An error when the layer keeps no memory there.
    pub fn cmd_clear_memory(&mut self, leg: Option<Leg>, layer: &str) -> Result<serde_json::Value, String> {
        let plan = match leg {
            Some(Leg::Design) => self
                .design
                .as_mut()
                .ok_or("no design leg on a single-leg (headless) run")?
                .plan
                .as_mut(),
            _ => self.plan.as_mut(),
        }
        .ok_or("no plan on that leg")?;
        if !plan.clear_memory(layer) {
            return Err(format!("layer {layer:?} keeps no memory on that leg (its effect defines neither `fn update` nor `fn tick`)"));
        }
        Ok(serde_json::json!({
            "ok": true,
            "layer": layer,
            "leg": match leg { Some(Leg::Design) => "design", _ => "live" },
        }))
    }

    /// `clip.transport` — pause / resume / seek one layer's clip on one leg
    /// (`None` = live; a single-leg run has only live), and report where it is.
    /// Runtime only, like a pin: never written into the scene.
    pub fn cmd_clip_transport(
        &mut self,
        leg: Option<Leg>,
        layer: &str,
        pause: Option<bool>,
        seek_sec: Option<f64>,
    ) -> Result<serde_json::Value, String> {
        let plan = match leg {
            Some(Leg::Design) => self
                .design
                .as_mut()
                .ok_or("no design leg on a single-leg (headless) run")?
                .plan
                .as_mut(),
            _ => self.plan.as_mut(),
        }
        .ok_or("no plan on that leg")?;
        let t = plan
            .clip_transport(layer, pause, seek_sec)
            .ok_or_else(|| format!("layer {layer:?} plays no clip on that leg"))?;
        let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
        Ok(serde_json::json!({
            "ok": true,
            "position_s": r3(t.position_sec),
            "duration_s": r3(t.duration_sec),
            "fps": r3(t.fps),
            "frames": t.frames,
            "rate": t.rate,
            "paused": t.paused,
            "in": t.window.start,
            "out": t.window.end,
            "bounce": t.window.bounce,
        }))
    }

    pub fn cmd_transport(
        &mut self,
        bpm: Option<f32>,
        resync: bool,
        sync: bool,
        leg: Option<Leg>,
    ) -> Result<serde_json::Value, String> {
        if let Some(b) = bpm {
            if !b.is_finite() || !(20.0..=400.0).contains(&b) {
                return Err(format!("bpm must be within 20..400, got {b}"));
            }
        }
        let live = leg != Some(Leg::Design);
        let design = leg != Some(Leg::Live) && self.two_leg;
        for (on, t) in [(live, &mut self.transport), (design, &mut self.design_transport)] {
            if !on {
                continue;
            }
            if let Some(b) = bpm {
                t.set_bpm(b);
            }
            if resync {
                t.resync();
            }
        }
        if sync && self.two_leg {
            self.design_transport.sync_from(&self.transport);
        }
        Ok(serde_json::json!({
            "ok": true,
            "live": { "bpm": self.transport.bpm(), "beats": self.transport.beats() },
            "design": { "bpm": self.design_transport.bpm(), "beats": self.design_transport.beats() },
        }))
    }

    /// `preview.setSource` — flip which composite the native preview blits.
    pub fn cmd_preview_source(&mut self, source: Leg) -> Result<serde_json::Value, String> {
        if !self.two_leg && source == Leg::Design {
            return Err("no design leg on a single-leg (headless) run".into());
        }
        self.preview_source = source;
        self.emit_deck();
        Ok(serde_json::json!({
            "ok": true,
            "source": match source { Leg::Live => "live", Leg::Design => "design" },
        }))
    }

    /// Advance the promote state machine (once per frame, after the
    /// transport steps). Bar-quantized fades start when the bar index
    /// crosses the armed boundary; ramp completion runs the pointer swap.
    fn update_promote(&mut self) {
        match self.promote {
            PromotePhase::Idle => {}
            PromotePhase::Pending { fade_ms, armed_bar } => {
                let bar = self.bar_time().floor().max(0.0) as u64;
                if bar != armed_bar {
                    log::info!("promote: bar boundary reached — fade starting ({fade_ms} ms)");
                    self.promote = PromotePhase::Ramping {
                        start: Instant::now(),
                        fade_ms,
                        gated: true,
                    };
                    self.mix = 0.0;
                    self.emit_deck();
                }
            }
            PromotePhase::Ramping {
                start,
                fade_ms,
                gated,
            } => {
                // Clip gate: a design leg that sat unrendered holds stale
                // clip frames (or none bound yet). Hold the fade at 0 for
                // the frame or two its decoders need, so neither a cut nor
                // a fade ever puts an old or blank clip frame on the
                // projector.
                let start = if gated {
                    let ready = self
                        .design
                        .as_ref()
                        .and_then(|d| d.plan.as_ref())
                        .is_none_or(PassPlan::clips_ready);
                    if !ready && start.elapsed() < PROMOTE_CLIP_GATE {
                        return;
                    }
                    if !ready {
                        log::warn!(
                            "promote: design clips not caught up after {} ms — taking anyway",
                            PROMOTE_CLIP_GATE.as_millis()
                        );
                    }
                    // shader-memory K10: the plan going live starts from live's memories
                    // (0 for a new layer or effect), now, so the fade already shows them.
                    if let (Some(gpu), Some(live), Some(design)) =
                        (self.gpu.as_ref(), self.plan.as_ref(), self.design.as_mut().and_then(|d| d.plan.as_mut()))
                    {
                        design.seed_memory_from(gpu, live);
                    }
                    let now = Instant::now();
                    self.promote = PromotePhase::Ramping {
                        start: now,
                        fade_ms,
                        gated: false,
                    };
                    now
                } else {
                    start
                };
                self.mix = if fade_ms <= 0.0 {
                    1.0
                } else {
                    (start.elapsed().as_secs_f32() * 1000.0 / fade_ms).min(1.0)
                };
                if self.mix >= 1.0 {
                    self.complete_promote();
                }
            }
        }
    }

    /// Ramp completion: live adopts design's already-built plan (zero
    /// rebuild, zero hitch on the projector leg — safe because picks are
    /// stateless and pipelines cache-hit), then design rebuilds from the
    /// same scene JSON on the leg nobody is projecting. Promote is
    /// semantically a **copy**: design keeps its content, so "promote, push
    /// further, promote again" needs no manual pull between rounds.
    fn complete_promote(&mut self) {
        let Some(design) = self.design.as_mut() else {
            self.promote = PromotePhase::Idle;
            self.mix = 0.0;
            return;
        };
        let Some(design_plan) = design.plan.take() else {
            log::error!("promote completion with no design plan — aborting");
            self.promote = PromotePhase::Idle;
            self.mix = 0.0;
            self.emit_deck();
            return;
        };
        // Pointer swap: the projector leg adopts the built plan.
        self.plan = Some(design_plan);
        self.scene = design.scene.clone();
        let raw = design.raw.clone();
        self.live_scene_state.set(raw);
        // §5.6 full-control-switch: live adopts design's *entire* control
        // state — masters (incl. speed), knobs, overrides, and the design
        // clock itself — so the promoted content continues exactly as it
        // looked in the design preview. Design keeps its copies (promote is
        // a copy, not an exchange).
        self.masters.copy_from(&self.design_masters);
        self.sliders.copy_from(&self.design_sliders);
        self.overrides.copy_from(&self.design_overrides);
        self.transport.sync_from(&self.design_transport);
        session::touch(&self.session_dirty);
        self.bus.emit_masters(MastersState {
            live: self.masters.snapshot(),
            design: self.design_masters.snapshot(),
            crossfade: self.crossfade.seconds(),
            clip_fade: self.clip_fade.seconds(),
            clip_fade_mode: self.clip_fade.mode(),
        });
        // Both composites hold identical content at this instant (the fade
        // just finished at mix=1), so snapping mix back to 0 is invisible.
        self.mix = 0.0;
        self.promote = PromotePhase::Idle;

        // Rebuild design's plan from the same scene in the "background" —
        // pipelines cache-hit, so this is buffer/bind-group creation only.
        let rebuilt = {
            let Self {
                gpu,
                pack,
                registry,
                design,
                scene_path,
                plan: live,
                ..
            } = self;
            let design = design.as_mut().expect("checked above");
            // Design reopens its own streams (never shared across legs) at
            // the playheads live just adopted, so the next TAKE is seamless.
            let carry = live.as_ref().map_or(Carry::Fresh, Carry::Mirror);
            gpu.as_mut().and_then(
                |g| match PassPlan::build(g, pack, &design.scene, registry, scene_dir(scene_path), carry) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        log::error!("design rebuild after promote failed: {e:#}");
                        None
                    }
                },
            )
        };
        if let Some(d) = self.design.as_mut() {
            d.plan = rebuilt;
        }
        self.gc_pipelines();
        log::info!("promote complete — design content is now live");
        self.emit_deck();
    }

    /// §5.6 — is anything consuming the design composite this frame? Both
    /// legs tick every frame (cheap; keeps transport/pick state coherent),
    /// but design's render passes only run on demand: every frame while the
    /// native preview shows DESIGN or a promote is pending/ramping (both
    /// composites must be current while the final pass lerps); and on
    /// `jpeg_wants` frames only when the JPEG `preview` stream (~15 Hz) is
    /// the sole consumer — rendering it every frame for a thumbnail sampled
    /// every ~66 ms was most of a design-leg GPU frame wasted.
    fn design_demand(&self, jpeg_subscribed: bool) -> bool {
        if !self.two_leg {
            return false;
        }
        let Some(plan) = self.design.as_ref().and_then(|d| d.plan.as_ref()) else {
            return false;
        };
        matches!(
            self.promote,
            PromotePhase::Pending { .. } | PromotePhase::Ramping { .. }
        ) || (self.preview_visible
            && !self.preview_params.program
            && !self.preview_params.file
            && self.preview_leg() == Leg::Design
            // Only the preview consumes it, so it renders at the preview's
            // rate; a clip leg stays per-frame for its decoders' prefetch.
            && (self.preview_due || plan.draws_clips()))
            || self.jpeg_wants(jpeg_subscribed, plan)
    }

    /// Occluded path only — is anything consuming the **live** composite?
    /// While the projector window is buried nothing presents it, so it
    /// renders only for the native preview (LIVE, or the program view,
    /// which samples it through the final pass) or the single-leg JPEG
    /// stream (headless samples live). The first visible `redraw`
    /// re-renders it from scratch, so skipping leaves nothing stale behind.
    fn live_demand_occluded(&self, jpeg_subscribed: bool) -> bool {
        (self.preview_visible
            && !self.preview_params.file
            && (self.preview_params.program || self.preview_leg() == Leg::Live))
            || (!self.two_leg
                && self.plan.as_ref().is_some_and(|p| self.jpeg_wants(jpeg_subscribed, p)))
    }

    /// Does the JPEG `preview` stream need `plan` (the leg it samples)
    /// rendered this frame? Only on capture frames (subscriber, interval up,
    /// nothing in flight) — except a plan drawing clips renders every frame
    /// while subscribed, since its decoders need a per-frame playhead.
    fn jpeg_wants(&self, subscribed: bool, plan: &PassPlan) -> bool {
        subscribed && (plan.draws_clips() || self.preview.capture_due())
    }

    /// The leg the native preview samples when it isn't the program view:
    /// the slot's explicit source (Prepare pins design), else the deck
    /// toggle. Always live on a single-leg run.
    fn preview_leg(&self) -> Leg {
        if !self.two_leg {
            return Leg::Live;
        }
        self.preview_params
            .source
            .map(Leg::from)
            .unwrap_or(self.preview_source)
    }

    fn emit_deck(&self) {
        let (state, fade_ms) = match self.promote {
            PromotePhase::Idle => ("idle", None),
            PromotePhase::Pending { fade_ms, .. } => ("pending", Some(fade_ms)),
            PromotePhase::Ramping { fade_ms, .. } => ("ramping", Some(fade_ms)),
        };
        self.bus.emit_deck(DeckSnapshot {
            promote: state.into(),
            mix: self.mix,
            fade_ms,
            quantize: match self.promote {
                PromotePhase::Pending { .. } => Some("bar".into()),
                _ => None,
            },
            preview_source: match self.preview_source {
                Leg::Live => "live".into(),
                Leg::Design => "design".into(),
            },
            two_leg: self.two_leg,
        });
    }

    pub fn scene(&self) -> &SceneFile {
        &self.scene
    }

    pub fn scene_path(&self) -> &std::path::Path {
        &self.scene_path
    }

    pub fn pack(&self) -> &LoadedPack {
        &self.pack
    }

    pub fn effects_dir(&self) -> Option<&std::path::Path> {
        self.effects_dir.as_deref()
    }

    /// True while the host has reported the output window fully occluded.
    /// While this holds, the host must drive `render_offscreen_frame`
    /// instead of `redraw` — see the field doc for the macOS swapchain trap.
    pub fn occluded(&self) -> bool {
        self.occluded
    }

    /// Host-reported occlusion transition (winit's `WindowEvent::Occluded`
    /// or a tao/NSWindow equivalent).
    pub fn set_occluded(&mut self, occluded: bool) {
        if self.occluded != occluded {
            log::info!(
                "projector window {} — {}",
                if occluded { "occluded" } else { "visible" },
                if occluded {
                    "rendering offscreen (composite + preview stay live)"
                } else {
                    "resuming swapchain presentation"
                }
            );
            // Snap the fps readout to the new mode instead of
            // blending 60 Hz and 30 Hz history across the switch.
            self.fps.reset();
        }
        self.occluded = occluded;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.resize(width, height);
            // §5.14 — the warp LUT is one texel per output pixel, so the
            // Align tab's handle→pixel readout and the LUT both follow the
            // swapchain. `gpu.resize` already flagged the reallocated LUT for
            // a rebake; this just republishes the size.
            let (w, h) = gpu.warp_size();
            if self.alignment.output() != (w, h) {
                self.alignment.set_output(w, h);
                self.bus.emit_alignment(self.alignment.to_json());
            }
        }
    }

    /// App-collapse Step 3 — attach the native operator-preview surface.
    /// Call after `init_gpu`; `target` is any rwh-0.6 window handle.
    pub fn attach_preview_surface(
        &mut self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("attach_preview_surface before init_gpu"))?;
        gpu.attach_preview(target, width, height)?;
        self.last_preview_uniforms = None;
        self.load_preview_photos();
        Ok(())
    }

    /// The surface photos only ever feed the preview, so they load on attach,
    /// not on headless runs. Missing or unreadable → the 1×1 black default,
    /// i.e. photo weight is moot.
    fn load_preview_photos(&mut self) {
        let calibration = crate::wall_model::Calibration::load_for_show(scene_dir(&self.scene_path)).unwrap_or_else(|e| {
            log::warn!("wall model: {e:#}; using the default dials");
            Default::default()
        });
        let Some(gpu) = self.gpu.as_mut() else { return };
        gpu.set_wall_calibration(&calibration);
        if let Some(rel) = self.pack.manifest.surface.as_deref() {
            let path = self.pack.pack_dir.join(rel);
            match image::open(&path) {
                Ok(img) => {
                    let rgba = img.to_rgba8();
                    gpu.set_surface_photo(rgba.as_raw(), rgba.width(), rgba.height(), &self.pack.coverage);
                    log::info!(
                        "preview surface photo loaded ({}x{})",
                        rgba.width(),
                        rgba.height()
                    );
                }
                Err(e) => log::warn!("surface photo {} unreadable: {e}", path.display()),
            }
        }
        if let Some(rel) = self.pack.manifest.surface_lit.as_deref() {
            let path = self.pack.pack_dir.join(rel);
            match image::open(&path) {
                Ok(img) => {
                    let rgba = img.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    let reflectance = wall_reflectance(&self.pack, &calibration, rgba.as_raw(), w, h);
                    gpu.set_surface_photo_lit(rgba.as_raw(), reflectance.as_deref().unwrap_or(rgba.as_raw()), w, h, &self.pack.coverage);
                }
                Err(e) => log::warn!("lit surface photo {} unreadable: {e}", path.display()),
            }
        }
        gpu.set_preview_lit(self.preview_params.surface_lit);
    }

    /// The composite's pixel size (the pack's atlas) — what a preview
    /// drawable never needs to exceed.
    pub fn composite_size(&self) -> (u32, u32) {
        (self.pack.atlas_width, self.pack.atlas_height)
    }

    pub fn resize_preview_surface(&mut self, width: u32, height: u32) {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.resize_preview(width, height);
        }
    }

    /// Cap the native preview's rate (`0` = every frame). Also paces a design
    /// leg only the preview consumes.
    pub fn set_preview_max_hz(&mut self, hz: u32) {
        self.preview_gate.set_hz(hz);
    }

    /// Composites rendered so far, `(live, design)`.
    pub fn composites_rendered(&self) -> (u64, u64) {
        (self.composites_live, self.composites_design)
    }

    /// Host-reported: present the preview surface each frame while true.
    /// The host owns the §3.1 responsibility — set false whenever the
    /// preview window is hidden or occluded.
    pub fn set_preview_visible(&mut self, visible: bool) {
        // Another room's slot (a leg / program view) actually showing
        // releases the Studio file and its decode thread, even if the
        // webview never sent `preview.file null`. Only a *visible* slot
        // counts: a hidden non-file config also arrives transiently (a
        // React remount, a page reload), on a different channel than
        // `preview.file`, and must not close a file that is about to show.
        if visible && !self.preview_params.file && self.file_preview.take().is_some() {
            log::info!("file preview closed (a leg view took the slot)");
        }
        if self.preview_visible != visible {
            log::info!(
                "native preview {}",
                if visible { "presenting" } else { "paused (slot hidden or window occluded)" }
            );
        }
        self.preview_visible = visible;
    }

    /// Host-set preview view parameters (D3) — which composite, program
    /// view, dim, photo/light weights. Takes effect next frame.
    pub fn set_preview_params(&mut self, params: PreviewParams) {
        self.preview_params = params;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_preview_lit(params.surface_lit);
        }
    }

    /// §2.10 bench: a windowless preview target, so a scenario can hold a
    /// slot visible (e.g. the Studio file preview) and pay its real cost.
    pub fn attach_preview_offscreen(&mut self, width: u32, height: u32) -> Result<()> {
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("attach_preview_offscreen before init_gpu"))?;
        gpu.attach_preview_offscreen(width, height);
        self.last_preview_uniforms = None;
        self.last_file_uniforms = None;
        self.load_preview_photos();
        Ok(())
    }

    /// `preview.file {path | null}` (studio plan P1): open one HAP clip (or
    /// a PNG/JPEG still) outside any scene for the Studio monitor, or close
    /// it. Relative paths resolve against the scene dir. Shown only while
    /// the slot's `PreviewParams::file` is set; never touches a leg.
    pub fn cmd_preview_file(&mut self, path: Option<String>) -> Result<serde_json::Value, String> {
        let Some(raw) = path else {
            if let Some(old) = self.file_preview.take() {
                log::info!("file preview closed ({})", old.path.display());
            }
            return Ok(serde_json::json!({ "path": null }));
        };
        let gpu = self.gpu.as_ref().ok_or("no GPU context")?;
        let path = scene_dir(&self.scene_path).join(&raw);
        // Drop the previous stream first: its thread ends on disconnect.
        self.file_preview = None;
        let started = Instant::now();
        let source = ImageSource::open(gpu, &path, 0.0, crate::video::ClipWindow::FULL).map_err(|e| format!("{e:#}"))?;
        let bind_group = gpu
            .file_preview_bind_group(source.view())
            .ok_or("no native preview attached")?;
        let (w, h) = source.size();
        let mut reply = serde_json::json!({
            "path": path.to_string_lossy(),
            "kind": if source.is_clip() { "clip" } else { "still" },
            "width": w,
            "height": h,
            "open_ms": (started.elapsed().as_secs_f64() * 1e4).round() / 10.0,
        });
        if let Some((fps, frames, duration)) = source.clip_timing() {
            reply["fps"] = serde_json::json!((fps * 1000.0).round() / 1000.0);
            reply["frames"] = serde_json::json!(frames);
            reply["duration_s"] = serde_json::json!((duration * 1000.0).round() / 1000.0);
        }
        log::info!("file preview opened: {} ({w}x{h})", path.display());
        self.last_file_uniforms = None;
        self.file_preview = Some(FilePreview {
            path,
            source,
            bind_group,
            opened: Instant::now(),
        });
        Ok(reply)
    }

    /// The file preview's contain-fit uniform for the current drawable.
    fn file_uniforms(&self) -> FilePreviewUniforms {
        let target = self.gpu.as_ref().and_then(|g| g.preview_size()).unwrap_or((1, 1));
        match &self.file_preview {
            Some(f) => FilePreviewUniforms::contain(f.source.size(), target, f.source.encoding()),
            None => FilePreviewUniforms::empty(),
        }
    }

    /// Studio file preview present (P1): upload the playhead frame, blit.
    fn present_file_preview(&mut self) {
        let uniforms = self.file_uniforms();
        let write = (self.last_file_uniforms.map(|u| bytemuck::bytes_of(&u).to_vec())
            != Some(bytemuck::bytes_of(&uniforms).to_vec()))
        .then_some(uniforms);
        self.last_file_uniforms = Some(uniforms);
        let ts = self.gpu_timer.as_mut().and_then(|t| t.writes(GpuPass::Preview));
        let Some(gpu) = self.gpu.as_ref() else { return };
        let (file, playhead) = match self.file_preview.as_mut() {
            Some(f) => (
                Some((&mut f.source, &f.bind_group)),
                f.opened.elapsed().as_secs_f64(),
            ),
            None => (None, 0.0),
        };
        match gpu.render_preview_file(file, playhead, write, ts) {
            Ok(true) => {
                if let Some(f) = self.file_preview.as_mut() {
                    f.source.after_submit();
                }
            }
            Ok(false) => {}
            Err(e) => log::warn!("file preview present failed: {e:?}"),
        }
    }

    pub fn preview_params(&self) -> PreviewParams {
        self.preview_params
    }

    /// Blit + present the preview if attached and visible. Errors degrade
    /// to a log line — the preview must never take the projector down.
    /// What it shows comes from the host's `PreviewParams` (D3): the program
    /// view runs the projector's exact uniforms (mix, live masters, warp,
    /// test pattern); otherwise one leg with that leg's own brightness /
    /// saturation masters (DESIGN was un-mastered until 2026-10-25 — the
    /// Master/Sat faders then did nothing visible while authoring) — then
    /// dim / photo / light weights.
    fn present_preview(&mut self) {
        if !self.preview_due {
            return;
        }
        if self.preview_params.file {
            self.present_file_preview();
            return;
        }
        let (input, uniforms) = self.preview_uniforms();
        if let Some(gpu) = self.gpu.as_mut().filter(|g| g.photo_blend_needs_bake()) {
            gpu.bake_photo_blend(timer_writes(&mut self.gpu_timer, GpuPass::PhotoBake));
        }
        let Some(gpu) = self.gpu.as_ref() else { return };
        let p = self.preview_params;
        let extra = PreviewExtraUniforms::new(p.dim, p.photo_weight, p.light_weight)
            .with_surface(p.surface, gpu.wall_luma(), gpu.room_gain(), gpu.wall_dials());
        // Upload only on change (masters, mix, params move rarely).
        let write = !self.last_preview_uniforms.is_some_and(|(i, u, x)| {
            i == input
                && bytemuck::bytes_of(&u) == bytemuck::bytes_of(&uniforms)
                && bytemuck::bytes_of(&x) == bytemuck::bytes_of(&extra)
        });
        self.last_preview_uniforms = Some((input, uniforms, extra));
        let ts = self.gpu_timer.as_mut().and_then(|t| t.writes(GpuPass::Preview));
        if let Err(e) = gpu.render_preview(input, uniforms, extra, write, ts) {
            log::warn!("preview present failed: {e:?}");
        }
    }

    fn preview_uniforms(&self) -> (PreviewInput, FinalPassUniforms) {
        if self.preview_params.program {
            return (PreviewInput::Program, self.final_pass_uniforms());
        }
        let leg = self.preview_leg();
        let uniforms = match leg {
            // The promote mix (0 outside a TAKE) so a LIVE monitor shows
            // the crossfade the projector gets, not the old look until the
            // swap. Design renders every frame while a promote ramps.
            Leg::Live => FinalPassUniforms::new(
                self.masters.brightness(),
                self.masters.saturation(),
                self.mix,
            ),
            // The design leg's own brightness/saturation (the Masters panel
            // writes both legs), no mix — so the faders read on the monitor
            // while authoring, not only on the projector.
            Leg::Design => FinalPassUniforms::new(
                self.design_masters.brightness(),
                self.design_masters.saturation(),
                0.0,
            ),
        };
        // The edge fade reads here too, sized on the composite (what this view
        // shows): with the projector off, the monitor is the only way to judge it.
        let fade = self.alignment.final_pass_inputs().edge_fade;
        let uniforms = uniforms.with_edge_fade(fade, self.composite_size());
        (PreviewInput::Leg(leg), uniforms)
    }

    /// §5.6 blanket leg rule: the JPEG `preview` channel is an authoring
    /// surface, so it samples the design composite in two-leg mode. Also
    /// drives in-flight `preview.snapshot` readbacks. `fresh` = the sampled
    /// composite was rendered this frame; a stream capture only kicks off
    /// then (demand-gated legs sit frames out).
    fn capture_preview_jpeg(&mut self, subscribed: bool, fresh: bool) {
        let stream = subscribed && fresh;
        if !stream && !self.preview.busy() {
            return;
        }
        let Self { gpu, preview, bus, two_leg, .. } = self;
        let Some(gpu) = gpu.as_ref() else { return };
        let texture = if *two_leg {
            gpu.design_texture.as_ref().unwrap_or(&gpu.composite_texture)
        } else {
            &gpu.composite_texture
        };
        preview.maybe_capture(gpu, bus, texture, stream);
    }

    /// `preview.snapshot` — render the native preview's current view
    /// (same params, same uniforms) offscreen at `width` (default: the
    /// slot's drawable width, capped at 1024) and reply with a JPEG once
    /// the readback is encoded. Errors when no slot is visible.
    pub fn cmd_preview_snapshot(
        &mut self,
        width: Option<u32>,
        reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    ) {
        let Some(gpu) = self.gpu.as_ref() else {
            let _ = reply.send(Err("no GPU context".into()));
            return;
        };
        let Some((sw, sh)) = gpu.preview_size().filter(|_| self.preview_visible) else {
            let _ = reply.send(Err(
                "no native preview slot is visible (open a room with a monitor/surface/warp view)".into(),
            ));
            return;
        };
        let w = width.unwrap_or(sw.min(1024)).clamp(16, 4096);
        let h = ((w as f64 * sh as f64 / sw.max(1) as f64).round() as u32).max(1);
        let (input, _) = self.preview_uniforms();
        let file_mode = self.preview_params.file;
        let draw = if file_mode {
            PreviewDraw::File(self.file_preview.as_ref().map(|f| &f.bind_group))
        } else {
            PreviewDraw::View(input)
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview snapshot encoder"),
            });
        let Some((buffer, bytes_per_row, bgra)) =
            gpu.encode_preview_snapshot(&mut encoder, draw, w, h)
        else {
            let _ = reply.send(Err("no native preview attached".into()));
            return;
        };
        gpu.queue.submit(std::iter::once(encoder.finish()));
        let meta = serde_json::json!({
            "params": self.preview_params,
            "leg": match input {
                _ if file_mode => "file",
                PreviewInput::Program => "program",
                PreviewInput::Leg(Leg::Live) => "live",
                PreviewInput::Leg(Leg::Design) => "design",
            },
            "file": self.file_preview.as_ref().map(|f| f.path.to_string_lossy().into_owned()),
            "slot_px": [sw, sh],
        });
        self.preview.push_snapshot(
            buffer,
            bytes_per_row,
            w,
            h,
            bgra,
            crate::telemetry::SnapshotReply { reply, meta },
        );
    }

    /// The plan whose structure telemetry reports — §5.6 full-control-switch:
    /// `frame_stats` counts + the `drivers` channel follow the deck toggle
    /// (the leg the UI is currently driving), so the rack shows the values
    /// your knobs actually move.
    fn stats_plan(&self) -> Option<&PassPlan> {
        if self.two_leg && self.preview_source == Leg::Design {
            self.design.as_ref().and_then(|d| d.plan.as_ref())
        } else {
            self.plan.as_ref()
        }
    }

    fn frame_counts(&self) -> FrameCounts {
        let (slices, passes) = self
            .stats_plan()
            .map(|p| {
                let n = p.layer_passes.len() as u32;
                (n, n + 1) // +1 for the final pass
            })
            .unwrap_or((0, 0));
        FrameCounts {
            mask_slices: slices,
            pipelines: self
                .gpu
                .as_ref()
                .map(|g| g.pipeline_cache.len() as u32)
                .unwrap_or(0),
            passes,
        }
    }

    /// §5.14 — the alignment state, shared with the control surface. Handed
    /// to hosts that want to read it without an RPC round trip.
    pub fn alignment(&self) -> &Arc<AlignmentState> {
        &self.alignment
    }

    /// Assemble the final-pass uniform for this frame: §5.4 masters, the
    /// §5.6 promote mix, and the §5.14 warp enable + background + test
    /// pattern. Cheap enough to rebuild per presented frame (48 bytes).
    fn final_pass_uniforms(&self) -> FinalPassUniforms {
        let inputs = self.alignment.final_pass_inputs();
        let pattern = self.alignment.test_pattern();
        // Line thickness in *source* uv. The pattern is generated in source
        // space (so it warps with the content), but it has to read as a thin
        // line on the wall, so scale it off the output's short axis.
        let output = self.alignment.output();
        let thickness = 1.5 / output.1.max(240) as f32;
        // §2.8 output transform. The fit rect is rebuilt from the live sizes
        // every frame (a handful of flops), so a resize or an alignment edit
        // lands next frame; the uniform upload stays deduped by bytes.
        let composite = self
            .gpu
            .as_ref()
            .map(|g| (g.composite_texture.width(), g.composite_texture.height()))
            .unwrap_or_else(|| self.composite_size());
        let fit = alignment::fit_rect(inputs.fit, composite, output);
        FinalPassUniforms::new(
            self.masters.brightness(),
            self.masters.saturation(),
            self.mix,
        )
        .with_warp(inputs.warp, inputs.background)
        .with_pattern(pattern.mode(), thickness, 8.0)
        .with_output_transform(inputs.flip_h, inputs.flip_v, fit)
        .with_edge_fade(inputs.edge_fade, output)
        .with_overlay(self.overlay.uniforms(composite))
    }

    /// Tick both legs, each against **its own** control state (§5.6
    /// full-control-switch: own transport/speed, own knobs, own overrides,
    /// own audioListen — shared raw audio signal). Both tick every frame;
    /// rendering the design composite is demand-gated separately.
    fn tick_legs(&mut self, render_live: bool, render_design: bool) {
        self.perf.before_tick(self.audio_state.packet_age_ms());
        let Self {
            perf,
            gpu,
            plan,
            design,
            transport,
            design_transport,
            audio_state,
            sliders,
            masters,
            overrides,
            design_sliders,
            design_masters,
            design_overrides,
            feeds,
            clip_fade,
            bus,
            ..
        } = self;
        let Some(gpu) = gpu.as_ref() else { return };
        let span = perf.begin();
        if let Some(plan) = plan.as_mut() {
            let ctx = transport.frame_context(audio_state, sliders, masters.audio_listen());
            plan.tick(gpu, &ctx, overrides, render_live);
        }
        let span = perf.lap(Stage::TickLive, span);
        if let Some(d) = design.as_mut() {
            if let Some(p) = d.plan.as_mut() {
                let ctx = design_transport.frame_context(
                    audio_state,
                    design_sliders,
                    design_masters.audio_listen(),
                );
                p.tick(gpu, &ctx, design_overrides, render_design);
            }
        }
        let span = perf.lap(Stage::TickDesign, span);
        // After the legs (their readers' draw flags are this frame's), on live's
        // clock, so the speed master, tempo and audio listen all apply.
        let ctx = transport.frame_context(audio_state, sliders, masters.audio_listen());
        let legs = feeds::Legs {
            live: plan.as_ref(),
            live_rendered: render_live,
            design: design.as_ref().and_then(|d| d.plan.as_ref()),
            design_rendered: render_design,
        };
        let bar = (transport.beats() / 4.0).floor().max(0.0) as u64;
        feeds.tick(gpu, &ctx, legs, bar, clip_fade.mode(), bus);
        perf.end(Stage::TickFeeds, span);
    }

    /// Hand the rendered legs' consumed clip staging slots back to their
    /// decoders, then fire completed map callbacks with **one** non-blocking
    /// poll for the frame (an unrendered leg consumed nothing).
    fn after_submit_legs(&mut self, live_rendered: bool, design_rendered: bool) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let mut clips = false;
        if live_rendered {
            if let Some(p) = self.plan.as_mut() {
                clips |= p.after_submit();
            }
        }
        if design_rendered {
            if let Some(p) = self.design.as_mut().and_then(|d| d.plan.as_mut()) {
                clips |= p.after_submit();
            }
        }
        clips |= self.feeds.after_submit();
        if clips {
            let _ = gpu.device.poll(wgpu::PollType::Poll);
        }
    }

    /// Step both legs' clocks (§5.4 speed master bends the musical clock —
    /// integrated, never a scaled absolute time; §5.6 each leg bends under
    /// its own speed master, so design at 4× never touches the show), then
    /// advance the promote machine.
    fn step_clocks(&mut self) {
        self.transport.step(self.masters.speed());
        if self.two_leg {
            self.design_transport.step(self.design_masters.speed());
        }
        self.update_promote();
    }

    /// Does the native preview present this frame? The Studio file monitor is
    /// exempt from the UI rate: a clip judged there must play at its own.
    fn preview_is_due(&mut self) -> bool {
        self.preview_visible && (self.preview_params.file || self.preview_gate.due(Instant::now()))
    }

    /// One presented frame (acquire → tick → record → submit → present).
    /// Must only be called while not occluded. On `AcquireError::Lost`/
    /// `Outdated` the host should query the window's current size and call
    /// [`Core::resize`]; on `OutOfMemory` it should shut down.
    ///
    /// **Acquire first, then tick** (§4 #9): `acquire` is where the frame
    /// waits for vsync (a window's next drawable; the bench's virtual
    /// vsync), so the clocks, the promote machine and both legs' driver
    /// eval + uniform upload run *after* it — a knob value read at tick
    /// reaches the GPU within the same frame's encode, not one vsync wait
    /// later. An `AcquireError` frame ticks nothing; the next step
    /// integrates the longer gap.
    pub fn redraw(&mut self) -> Result<(), crate::gpu::AcquireError> {
        let span = self.perf.enter();
        if self.gpu.is_none() || self.plan.is_none() {
            self.step_clocks();
            self.perf.end(Stage::TickLive, span);
            return Ok(());
        }
        // `acquire` is vsync backpressure, timed even when it errors so a
        // `AcquireError` frame's wait still lands somewhere.
        let timed = self.gpu_timer.as_ref().is_some_and(GpuTimer::recording);
        let acquired = self.gpu.as_ref().expect("checked above").acquire_output(timed);
        let span = self.perf.lap(Stage::Acquire, span);
        let frame = acquired?;
        self.step_clocks();
        self.perf.end(Stage::TickLive, span);
        self.preview_due = self.preview_is_due();
        // Demand after the promote step (it can start/finish a TAKE): an
        // unrendered design leg still ticks (clock, picks) but skips its
        // uniform upload.
        let jpeg_subscribed = self.bus.subscriber_count("preview") > 0;
        let design_demand = self.design_demand(jpeg_subscribed);
        self.tick_legs(true, design_demand);

        let gpu = self.gpu.as_ref().expect("checked above");
        let plan = self.plan.as_mut().expect("promote keeps a live plan");
        let span = self.perf.begin();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });
        // Perf PM2: the previous frame's timestamps resolve here — every
        // pass of that frame has been submitted by now.
        if let Some(t) = self.gpu_timer.as_mut() {
            t.encode_resolve(&mut encoder);
        }
        // 0) §5.14 warp bake — edit-triggered, not per frame, and encoded
        //    into this same encoder so it costs no extra submit. The dirty
        //    flags are consumed *after* the swapchain frame is in hand, so a
        //    `AcquireError` bail-out can't swallow a pending rebake.
        if self.alignment.take_render_dirty() || gpu.warp_needs_bake() {
            gpu.write_warp_uniforms(&self.alignment.bake_uniforms());
            gpu.encode_warp_bake(&mut encoder, timer_writes(&mut self.gpu_timer, GpuPass::WarpBake));
        }
        // shader-memory P2: one bake tile for the whole engine (≤ 2 ms of GPU).
        gpu.bakes.encode_step(gpu, &mut encoder, &mut self.gpu_timer);
        // Feeds first: both legs' readers sample what this draws.
        self.feeds.encode(gpu, &mut encoder, &mut self.gpu_timer);
        // 1) Live leg → live composite (clip uploads first, same encoder).
        plan.encode_uploads(gpu, &mut encoder);
        plan.encode_stages(gpu, &mut encoder, &mut self.gpu_timer);
        plan.encode_composite(
            gpu,
            &mut encoder,
            &gpu.composite_view,
            timer_writes(&mut self.gpu_timer, GpuPass::CompositeLive),
        );
        self.composites_live += 1;
        // 2) Design leg → design composite, only when something consumes it.
        //    An idle design leg asks its clips for nothing, so they decode
        //    nothing.
        let mut design_rendered = false;
        if design_demand {
            if let (Some(d), Some(view)) = (self.design.as_mut(), gpu.design_view.as_ref()) {
                if let Some(p) = d.plan.as_mut() {
                    p.encode_uploads(gpu, &mut encoder);
                    p.encode_stages(gpu, &mut encoder, &mut self.gpu_timer);
                    p.encode_composite(
                        gpu,
                        &mut encoder,
                        view,
                        timer_writes(&mut self.gpu_timer, GpuPass::CompositeDesign),
                    );
                    design_rendered = true;
                    self.composites_design += 1;
                }
            }
        }
        // 3) Final pass: live × design lerped by the promote mix → masters
        //    → alignment warp → swapchain. Brightness/saturation refresh per
        //    presented frame so a master move lands next frame.
        let final_uniforms = self.final_pass_uniforms();
        if !self
            .last_final_uniforms
            .is_some_and(|u| bytemuck::bytes_of(&u) == bytemuck::bytes_of(&final_uniforms))
        {
            gpu.write_final_pass(&final_uniforms);
            self.last_final_uniforms = Some(final_uniforms);
        }
        gpu.encode_final(&mut encoder, frame.view(), timer_writes(&mut self.gpu_timer, GpuPass::Final));
        let commands = encoder.finish();
        let span = self.perf.lap(Stage::Encode, span);
        // A GPU-timed frame runs alone on the GPU (window only — offscreen
        // drained in `acquire`). A wait, so it's charged to `acquire`.
        let span = if gpu.drain_before_timed_submit(timed) {
            self.perf.lap(Stage::Acquire, span)
        } else {
            span
        };
        let submitted = gpu.queue.submit(std::iter::once(commands));
        gpu.bakes.after_submit();
        let span = self.perf.lap(Stage::Submit, span);
        gpu.present(frame, submitted);
        let span = self.perf.lap(Stage::Present, span);
        self.perf.after_submit();
        self.after_submit_legs(true, design_rendered);
        if let Some(t) = self.gpu_timer.as_mut() {
            t.after_submit(&mut self.perf);
        }
        let span = self.perf.lap(Stage::Submit, span);

        self.present_preview();
        if let Some(t) = self.gpu_timer.as_mut() {
            t.end_frame(&mut self.perf);
        }
        let span = self.perf.lap(Stage::PreviewPresent, span);
        let counts = self.frame_counts();
        self.fps.mark(&self.bus, counts, true);
        let span = self.perf.lap(Stage::Telemetry, span);
        // §6.4 demand-gated capture: the JPEG readback path only runs
        // when someone actually subscribes to the `preview` channel
        // (remote WS clients; the webview's Prepare canvas underlay).
        let fresh = self.jpeg_source_fresh(true, design_rendered);
        self.capture_preview_jpeg(jpeg_subscribed, fresh);
        self.perf.end(Stage::PreviewJpeg, span);
        self.perf.end_frame(true, self.changes.rev());
        Ok(())
    }

    /// Did the composite the JPEG stream samples render this frame? Design
    /// in two-leg mode (a missing design plan leaves nothing to wait for,
    /// so its texture is captured as is), live headless.
    fn jpeg_source_fresh(&self, live_rendered: bool, design_rendered: bool) -> bool {
        if self.two_leg {
            design_rendered || self.design.as_ref().and_then(|d| d.plan.as_ref()).is_none()
        } else {
            live_rendered
        }
    }

    /// One frame with no swapchain interaction — used while occluded so the
    /// composites (and therefore the operator preview) keep updating without
    /// the render thread blocking on the throttled window. No homography
    /// pass runs here, so the brightness/saturation masters don't apply —
    /// by design, the preview shows the un-mastered composite.
    pub fn render_offscreen_frame(&mut self) {
        let span = self.perf.enter();
        self.transport.step(self.masters.speed());
        if self.two_leg {
            self.design_transport.step(self.design_masters.speed());
        }
        self.update_promote();
        self.perf.end(Stage::TickLive, span);
        if self.gpu.is_none() || self.plan.is_none() {
            return;
        }
        self.preview_due = self.preview_is_due();
        let jpeg_subscribed = self.bus.subscriber_count("preview") > 0;
        let design_demand = self.design_demand(jpeg_subscribed);
        let live_demand = self.live_demand_occluded(jpeg_subscribed);
        self.tick_legs(live_demand, design_demand);
        let mut design_rendered = false;
        let span = self.perf.begin();
        {
            let gpu = self.gpu.as_ref().expect("checked above");
            let plan = self.plan.as_mut().expect("checked above");
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("offscreen frame encoder"),
                });
            if let Some(t) = self.gpu_timer.as_mut() {
                t.encode_resolve(&mut encoder);
            }
            // The program-view preview (Align) reads the warp LUT, so alignment
            // edits must rebake it even while the projector is buried.
            if self.preview_visible
                && self.preview_params.program
                && (self.alignment.take_render_dirty() || gpu.warp_needs_bake())
            {
                gpu.write_warp_uniforms(&self.alignment.bake_uniforms());
                gpu.encode_warp_bake(&mut encoder, timer_writes(&mut self.gpu_timer, GpuPass::WarpBake));
            }
            // Bakes move on whatever the output does: a buried projector still has a wall.
            gpu.bakes.encode_step(gpu, &mut encoder, &mut self.gpu_timer);
            self.feeds.encode(gpu, &mut encoder, &mut self.gpu_timer);
            // Nothing presents the live composite while buried: it renders
            // only for a preview / JPEG consumer (`live_demand_occluded`).
            if live_demand {
                plan.encode_uploads(gpu, &mut encoder);
                plan.encode_stages(gpu, &mut encoder, &mut self.gpu_timer);
                plan.encode_composite(
                    gpu,
                    &mut encoder,
                    &gpu.composite_view,
                    timer_writes(&mut self.gpu_timer, GpuPass::CompositeLive),
                );
            }
            if design_demand {
                if let (Some(d), Some(view)) = (self.design.as_mut(), gpu.design_view.as_ref()) {
                    if let Some(p) = d.plan.as_mut() {
                        p.encode_uploads(gpu, &mut encoder);
                        p.encode_stages(gpu, &mut encoder, &mut self.gpu_timer);
                        p.encode_composite(
                            gpu,
                            &mut encoder,
                            view,
                            timer_writes(&mut self.gpu_timer, GpuPass::CompositeDesign),
                        );
                        design_rendered = true;
                    }
                }
            }
            let commands = encoder.finish();
            let span = self.perf.lap(Stage::Encode, span);
            // Same timed-frame isolation as `redraw` (no vsync here, so the
            // wait is all GPU tail).
            let timed = self.gpu_timer.as_ref().is_some_and(GpuTimer::recording);
            let span = if gpu.drain_before_timed_submit(timed) {
                self.perf.lap(Stage::Acquire, span)
            } else {
                span
            };
            gpu.queue.submit(std::iter::once(commands));
            gpu.bakes.after_submit();
            self.perf.end(Stage::Submit, span);
        }
        let span = self.perf.begin();
        self.perf.after_submit();
        self.after_submit_legs(live_demand, design_rendered);
        if let Some(t) = self.gpu_timer.as_mut() {
            t.after_submit(&mut self.perf);
        }
        let span = self.perf.lap(Stage::Submit, span);
        // The native preview keeps presenting while the projector window is
        // buried — that's the whole point of the occluded path.
        self.present_preview();
        if let Some(t) = self.gpu_timer.as_mut() {
            t.end_frame(&mut self.perf);
        }
        let span = self.perf.lap(Stage::PreviewPresent, span);
        let counts = self.frame_counts();
        self.fps.mark(&self.bus, counts, false);
        let span = self.perf.lap(Stage::Telemetry, span);
        let fresh = self.jpeg_source_fresh(live_demand, design_rendered);
        self.capture_preview_jpeg(jpeg_subscribed, fresh);
        self.perf.end(Stage::PreviewJpeg, span);
        self.perf.end_frame(false, self.changes.rev());
    }

    /// Periodic telemetry the UI depends on: `drivers` (~10 Hz), `audio`
    /// (~30 Hz), `connectivity` (piggybacks on the 1 Hz audio pill).
    /// `audio` / `transport` / `drivers` are built only while someone
    /// subscribes (the operator UI demands them per visible control —
    /// `wzrd-app` `telemetry_demand`); none is sticky, so a skipped emit
    /// loses nothing a late subscriber would replay.
    fn emit_periodic_telemetry(&mut self, connectivity_heartbeat: bool) {
        if self.last_audio_emit.elapsed() >= Duration::from_millis(33) {
            if self.bus.subscriber_count("audio") > 0 {
                self.bus.emit_audio(AudioSnapshot {
                    band_low: self.audio_state.band(crate::osc::AudioBand::Low),
                    band_mid: self.audio_state.band(crate::osc::AudioBand::Mid),
                    band_high: self.audio_state.band(crate::osc::AudioBand::High),
                    onset_low: self
                        .audio_state
                        .onset_envelope(crate::osc::AudioBand::Low, 0.18),
                    onset_mid: self
                        .audio_state
                        .onset_envelope(crate::osc::AudioBand::Mid, 0.15),
                    onset_high: self
                        .audio_state
                        .onset_envelope(crate::osc::AudioBand::High, 0.10),
                });
            }
            // Musical clock for the UI's beat lamps + BPM readout, both legs
            // (their grids can drift while design speed differs).
            if self.bus.subscriber_count("transport") > 0 {
                self.bus.emit(
                    "transport",
                    serde_json::json!({
                        "live": { "bpm": self.transport.bpm(), "beats": self.transport.beats() },
                        "design": {
                            "bpm": self.design_transport.bpm(),
                            "beats": self.design_transport.beats(),
                        },
                    }),
                );
            }
            self.last_audio_emit = Instant::now();
        }

        if self.last_drivers_emit.elapsed() >= Duration::from_millis(100)
            && self.bus.subscriber_count("drivers") > 0
        {
            // §5.6 full-control-switch: the driver rack reads whichever leg
            // the deck toggle selects, evaluated with that leg's own
            // transport/knobs/overrides.
            let control_design = self.two_leg && self.preview_source == Leg::Design;
            if let Some(plan) = self.stats_plan() {
                let rows = if control_design {
                    let ctx = self.design_transport.frame_context(
                        &self.audio_state,
                        &self.design_sliders,
                        self.design_masters.audio_listen(),
                    );
                    plan.driver_rows(&ctx, &self.design_overrides)
                } else {
                    let ctx = self.transport.frame_context(
                        &self.audio_state,
                        &self.sliders,
                        self.masters.audio_listen(),
                    );
                    plan.driver_rows(&ctx, &self.overrides)
                };
                self.bus.emit_drivers(DriverSnapshot { drivers: rows });
            }
            self.last_drivers_emit = Instant::now();
        }

        // Deck trickle while a fade ramps (~10 Hz) so the UI's mix readout
        // moves; transitions emit immediately from the state machine.
        if matches!(self.promote, PromotePhase::Ramping { .. })
            && self.last_deck_emit.elapsed() >= Duration::from_millis(100)
        {
            self.emit_deck();
            self.last_deck_emit = Instant::now();
        }

        if connectivity_heartbeat {
            let osc_state = if self.audio_state.is_fresh(2_000) {
                ("ok", None)
            } else if self.audio_state.last_packet_ms() == 0 {
                ("down", Some("no packets yet".to_string()))
            } else {
                ("warn", Some("stale (>2s)".to_string()))
            };
            self.bus.emit_connectivity(Connectivity {
                osc: ConnectivityCell {
                    status: osc_state.0.into(),
                    detail: osc_state.1,
                },
                file_watcher: ConnectivityCell {
                    status: if self.watcher.is_some() { "ok" } else { "down" }.into(),
                    detail: self
                        .watcher
                        .is_none()
                        .then(|| "watcher failed to start".to_string()),
                },
                ws: ConnectivityCell {
                    status: if self.ws_handle.is_some() { "ok" } else { "down" }.into(),
                    detail: self
                        .ws_handle
                        .is_none()
                        .then(|| "engine running headless (no --ws-addr)".to_string()),
                },
            });
        }
    }

    /// Frame-boundary housekeeping, host-agnostic: drain IPC commands, poll
    /// the file watcher, emit the audio-freshness pill + periodic telemetry.
    /// The host calls this once per loop iteration (winit: `about_to_wait`)
    /// before pacing and requesting the next frame.
    pub fn poll_inbound(&mut self) {
        // Drain IPC commands first — they can race the file watcher on the
        // same files but are individually cheaper.
        let span = self.perf.enter();
        let queue: Vec<_> = self.cmd_rx.try_iter().collect();
        for cmd in queue {
            self.perf.note_cmd(cmd.cmd.kind(), cmd.queued_at.elapsed());
            rpc::handle(self, cmd);
        }
        self.poll_feather_bake();
        self.poll_surface();
        let span = self.perf.lap(Stage::InboundCmds, span);

        let changes = self
            .watcher
            .as_mut()
            .map(|w| w.poll())
            .unwrap_or_default();
        for change in changes {
            self.perf.note_reload();
            match change {
                ChangeKind::Effects => self.reload_effects(),
                ChangeKind::Scene => self.reload_scene(),
                ChangeKind::Surface => self.reload_surface(),
            }
        }
        let span = self.perf.lap(Stage::InboundWatch, span);

        // §5.6 pre-flight probe: run a few ms of probe frames between live
        // frames while an apply is waiting on its verdict.
        if matches!(self.pending_apply, Some(PendingDesignApply { stage: ApplyStage::Probing(_), .. })) {
            self.perf.note_probe_step();
        }
        self.step_probe();
        self.step_feed_cues();
        let span = self.perf.lap(Stage::InboundProbe, span);

        // §5.6 design-leg autosave: debounce-write the draft ~2 s after the
        // last applied edit so a crash mid-design can't eat it.
        self.flush_design_autosave();

        // Audio freshness pill — emit on transition and on a 1 Hz heartbeat
        // so the UI has *something* to display before the first transition.
        let fresh = self.audio_state.is_fresh(2_000);
        let stamp = self.audio_state.last_packet_ms();
        let heartbeat = self.last_audio_pill.elapsed() >= Duration::from_secs(1);
        if heartbeat || self.audio_was_fresh != Some(fresh) {
            self.bus.emit_audio_freshness(fresh, stamp);
            self.audio_was_fresh = Some(fresh);
            self.last_audio_pill = Instant::now();
        }
        let features_rev = self.audio_state.features_rev();
        if self.audio_features_rev != Some(features_rev) {
            self.bus.emit_audio_features(&self.audio_state.feature_list());
            self.audio_features_rev = Some(features_rev);
        }

        let span = self.perf.lap(Stage::InboundMisc, span);

        // Live-value channels the operator UI renders (driver rack, audio
        // strip, connectivity panel).
        self.emit_periodic_telemetry(heartbeat);
        self.emit_perf();
        let span = self.perf.lap(Stage::Telemetry, span);

        // §5.3 session sidecar — debounced persist of operator state
        // (masters, knobs, overrides). One write ~1.5 s after the last
        // touch, not one per slider tick.
        let dirty_ms = self.session_dirty.load(Ordering::Relaxed);
        if dirty_ms != 0 && session::now_ms().saturating_sub(dirty_ms) >= 1_500 {
            if let Err(err) = self.save_session() {
                log::warn!("session sidecar write failed: {err:#}");
            }
        }

        // §5.14 — same policy, its own file and its own (shorter) debounce:
        // a drag is a continuous stream of edits, and the operator expects
        // the alignment to have survived the moment they let go.
        let align_dirty = self.alignment.persist_dirty_ms();
        if align_dirty != 0 && session::now_ms().saturating_sub(align_dirty) >= 1_000 {
            if let Err(err) = self.save_alignment() {
                log::warn!("alignment write failed: {err:#}");
            }
        }

        // §5.11 — SIGTERM/SIGINT: snapshot the session, then ask the host to
        // exit. The host polls `exit_requested()` after this call.
        if self.term_flag.swap(false, Ordering::Relaxed) {
            log::info!("termination signal — snapshotting session and exiting");
            if let Err(err) = self.save_session() {
                log::warn!("session snapshot on shutdown failed: {err:#}");
            }
            if let Err(err) = self.save_alignment() {
                log::warn!("alignment snapshot on shutdown failed: {err:#}");
            }
            self.exit_requested = true;
        }
        self.perf.end(Stage::InboundMisc, span);
    }

    /// Perf-monitor PM1 — a frozen spike as soon as it's ready, and the
    /// 2 Hz `perf` aggregate. Resource counts + the GPU byte inventory are
    /// gathered here (1 Hz) because only Core can see the GPU context.
    fn emit_perf(&mut self) {
        if !self.perf.on() {
            return;
        }
        if self.perf.emit_due() && self.perf.slow_due() {
            let resources = self
                .gpu
                .as_ref()
                .map(|g| perf::wgpu_resources(g.instance(), g.backend()))
                .unwrap_or(serde_json::Value::Null);
            let bytes = self.gpu_bytes();
            self.perf.set_slow_inputs(resources, bytes);
        }
        // Only the 2 Hz aggregate reads it — skip the ring lock + clones on
        // the other frames.
        let last_change = if self.perf.emit_due() {
            self.changes.recent(1).pop().map(|e| {
                serde_json::json!({ "epoch": e.epoch, "rev": e.rev, "actor": e.actor, "facet": e.facet })
            })
        } else {
            None
        };
        self.perf.emit(&self.bus, last_change);
    }

    /// What the feed tests look at.
    #[cfg(test)]
    pub(crate) fn feed_parts(&self) -> (&Feeds, &GpuContext) {
        (&self.feeds, self.gpu.as_ref().expect("GPU is up"))
    }

    /// Own GPU-memory inventory: every long-lived texture/buffer the engine
    /// holds, sized from its descriptor (portable — no Metal-only query).
    /// Covers the GPU context (composites, atlas, warp LUT, swapchains),
    /// both legs' clip/still inputs and the preview readback buffer.
    fn gpu_bytes(&self) -> Option<u64> {
        let gpu = self.gpu.as_ref()?;
        let mut total = gpu.owned_bytes();
        let plans = self
            .plan
            .iter()
            .chain(self.design.as_ref().and_then(|d| d.plan.as_ref()));
        for plan in plans {
            total += plan.image_gpu_bytes() + plan.memory_gpu_bytes();
        }
        total += self.feeds.gpu_bytes();
        total += self.preview.gpu_bytes();
        total += self.file_preview.as_ref().map_or(0, |f| f.source.gpu_bytes());
        total += self.gpu_timer.as_ref().map_or(0, GpuTimer::gpu_bytes);
        Some(total)
    }

    /// True once a termination signal asked for a graceful exit. The host
    /// checks this each loop iteration and tears the event loop down.
    pub fn exit_requested(&self) -> bool {
        self.exit_requested
    }

    /// Host-initiated shutdown hook (window close). Persists the session
    /// sidecar so knobs/masters survive to the next run.
    pub fn on_exit(&mut self) {
        if let Err(err) = self.save_session() {
            log::warn!("session snapshot on exit failed: {err:#}");
        }
        if let Err(err) = self.save_alignment() {
            log::warn!("alignment snapshot on exit failed: {err:#}");
        }
    }

    /// §5.14 — write `alignment.json` now. Clears the dirty stamp first so an
    /// edit racing the write just re-dirties and gets the next debounce. A
    /// clean document is a no-op, so shutdown hooks can call this blindly.
    pub fn save_alignment(&mut self) -> Result<Option<PathBuf>> {
        if self.alignment.persist_dirty_ms() == 0 {
            return Ok(None);
        }
        self.alignment.clear_persist_dirty();
        let doc = self.alignment.doc();
        alignment::save(&self.alignment_path, &doc)?;
        log::info!("alignment written: {}", self.alignment_path.display());
        Ok(Some(self.alignment_path.clone()))
    }

    /// §5.6 design-leg autosave — debounced write to
    /// `<scene_dir>/.wzrd/design.scene.json` (atomic temp + rename), offered
    /// back into the design leg at next boot.
    fn flush_design_autosave(&mut self) {
        let Some(design) = self.design.as_mut() else { return };
        let Some(dirty_at) = design.autosave_dirty_at else { return };
        if dirty_at.elapsed() < Duration::from_secs(2) {
            return;
        }
        design.autosave_dirty_at = None;
        let path = design_autosave_path(&self.scene_path);
        let write = (|| -> Result<()> {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let tmp = path.with_extension("json.tmp");
            std::fs::write(&tmp, design.raw.as_bytes())?;
            std::fs::rename(&tmp, &path)?;
            Ok(())
        })();
        match write {
            Ok(()) => log::debug!("design draft autosaved to {}", path.display()),
            Err(e) => log::warn!("design autosave failed: {e:#}"),
        }
    }

    /// §5.3 — write the session sidecar now. Clears the dirty stamp first so
    /// a change racing the write just re-dirties and gets the next debounce.
    pub fn save_session(&mut self) -> Result<PathBuf> {
        self.session_dirty.store(0, Ordering::Relaxed);
        let mut file = SessionFile {
            version: crate::session::SESSION_VERSION,
            projector_calibration: self.session_calibration,
            masters: Some(self.masters.snapshot()),
            crossfade: Some(self.crossfade.seconds()),
            clip_fade: Some(self.clip_fade.seconds()),
            clip_fade_mode: Some(self.clip_fade.mode()),
            cost_thresholds: Some(self.probe_thresholds.snapshot()),
            ..Default::default()
        };
        for (name, value) in self.sliders.snapshot() {
            file.params.insert(name, value);
        }
        for (layer, param, value) in self.overrides.snapshot() {
            file.overrides.entry(layer).or_default().insert(param, value);
        }
        session::save(&self.session_path, &file)?;
        log::info!("session sidecar written: {}", self.session_path.display());
        Ok(self.session_path.clone())
    }

    /// §5.5 — serve `effect.describe` from the render thread's registry.
    pub fn describe_effects(&self, name: Option<&str>) -> Result<serde_json::Value> {
        let mut described = self.registry.describe(name)?;
        match described.get_mut("effects").and_then(|e| e.as_array_mut()) {
            Some(all) => all.iter_mut().for_each(|e| self.add_cost(e)),
            None => self.add_cost(&mut described),
        }
        Ok(described)
    }

    /// The operator's cost cue, judged per effect: `cost_band` + `cost_ms`, or
    /// neither until the effect has been measured. Built-ins are cheap by
    /// construction and never probed.
    fn add_cost(&self, described: &mut serde_json::Value) {
        let Some(name) = described.get("name").and_then(|n| n.as_str()) else { return };
        let Ok(def) = self.registry.resolve_named(name) else { return };
        match &def.kind {
            EffectKind::User { pipeline_key, .. } => {
                if let Some(ms) = self.verdicts.as_ref().and_then(|v| v.predicted_ms(pipeline_key)) {
                    described["cost_ms"] = serde_json::json!(ms);
                    described["cost_band"] = serde_json::json!(self.probe_thresholds.band(ms).as_str());
                }
            }
            _ => described["cost_band"] = serde_json::json!("green"),
        }
    }

    /// Control-surface handle for an embedding host (app-collapse Step 2):
    /// the same inline-dispatch context + command channel the WS server
    /// uses, so an in-process consumer (`rpc::dispatch`) exercises the
    /// identical §3.11 method set with no second code path. Command-channel
    /// senders fail once Core (the receiver) is gone — that's how a host
    /// detects a dead render thread.
    pub fn control_channel(
        &self,
    ) -> (RpcContext, crossbeam_channel::Sender<EngineCommand>) {
        (self.rpc_ctx.clone(), self.cmd_tx.clone())
    }

    /// Step-2 runtime-spike hook: forcibly destroy the wgpu device to
    /// simulate a mid-show device loss. Subsequent GPU work errors out (the
    /// default uncaptured-error handler panics on the render thread) —
    /// used to prove crash containment + state integrity, never in a show.
    pub fn spike_force_device_loss(&self) {
        if let Some(gpu) = self.gpu.as_ref() {
            log::warn!("SPIKE: forcing wgpu device destroy (simulated device loss)");
            gpu.device.destroy();
        }
    }

    /// Frame-pacing cap. macOS Metal disables vsync throttling for
    /// occluded surfaces, so without this the render thread freewheels at
    /// 2000+ fps and the preview readback can't keep up. Sleeping here
    /// keeps CPU + GPU in lockstep and makes "fps drops under heavy
    /// shaders" actually observable.
    ///
    /// While occluded we self-pace at ~30 Hz — enough to feed the 15 fps
    /// preview with headroom, without burning GPU on frames nobody sees.
    ///
    /// Blocks (sleeps) until the frame budget has elapsed since the previous
    /// call; the host then requests/renders the next frame.
    /// Test/host hook: is a probe currently holding a design apply?
    pub fn probe_in_flight(&self) -> bool {
        self.pending_apply.is_some()
    }

    /// Bench host: when the background effect warm-up may run. Set before
    /// `init_gpu_offscreen`.
    pub fn set_effect_warm(&mut self, warm: EffectWarm) {
        self.effect_warm = warm;
    }

    /// PM3 bench host: the frame profiler (to record the measured window).
    pub fn perf_mut(&mut self) -> &mut Perf {
        &mut self.perf
    }

    /// PM3 bench host: wgpu live-resource counts (the leak signal) and the
    /// adapter the context runs on; `None` before `init_gpu*`.
    pub fn gpu_resources(&self) -> Option<serde_json::Value> {
        let g = self.gpu.as_ref()?;
        Some(perf::wgpu_resources(g.instance(), g.backend()))
    }

    pub fn adapter_info(&self) -> Option<wgpu::AdapterInfo> {
        self.gpu.as_ref().map(GpuContext::adapter_info)
    }

    /// `overlay.set`: all of it applies, or none of it does. The image was decoded
    /// off this thread.
    pub fn cmd_overlay_set(
        &mut self,
        patch: crate::overlay::OverlayPatch,
        image: Option<crate::overlay::OverlayImage>,
    ) -> Result<serde_json::Value, String> {
        let next = self.overlay.patched(&patch, image.as_ref())?;
        let gpu = self.gpu.as_mut().ok_or("no GPU context")?;
        if let Some(i) = &image {
            gpu.set_overlay_image(&i.rgba, i.width, i.height);
        }
        self.overlay = next;
        Ok(self.overlay.to_json())
    }

    /// `--still`: put the live clock at `sec`.
    pub fn seek_transport(&mut self, sec: f64) {
        self.transport.seek(sec);
    }

    /// `--still`: the live plan (`None` after a failed boot build), and what it
    /// resolves effects and reads audio through.
    pub fn live_plan(&self) -> Option<&PassPlan> {
        self.plan.as_ref()
    }

    pub fn registry(&self) -> &EffectRegistry {
        &self.registry
    }

    /// `--still`'s memory diagnosis (K14): NaN/Inf in an update mark the clamp.
    pub fn set_memory_diagnosis(&mut self, on: bool) {
        if let Some(plan) = self.plan.as_mut() {
            plan.diagnose_memory = on;
        }
    }

    /// `--still`: every memory of the live plan, read back (blocking) as `(layer, box
    /// uv, per-channel mean, per-channel max |v|)`.
    pub fn read_memories(&self) -> Vec<(String, [f32; 4], [f32; 4], [f32; 4])> {
        match (self.gpu.as_ref(), self.plan.as_ref()) {
            (Some(gpu), Some(plan)) => plan.read_memories(gpu),
            _ => Vec::new(),
        }
    }

    /// `--still`: the live plan keeps slots (K12), so its moments are simulated from 0.
    pub fn keeps_slots(&self) -> bool {
        self.plan.as_ref().is_some_and(|p| p.slot_layers().next().is_some())
    }

    pub fn audio_state(&self) -> &AudioFeatures {
        &self.audio_state
    }

    pub fn pace_frame(&mut self) {
        let budget = if self.occluded {
            // Nothing reaches the wall, so a leg preview's rate can pace the loop.
            let mut floor = Duration::from_millis(33);
            if self.preview_visible && !self.preview_params.file {
                floor = floor.max(self.preview_gate.interval().unwrap_or_default());
            }
            Some(self.frame_budget.map_or(floor, |b| b.max(floor)))
        } else {
            self.frame_budget
        };
        let span = self.perf.enter();
        if let Some(budget) = budget {
            if let Some(last) = self.last_redraw_request {
                let elapsed = last.elapsed();
                if elapsed < budget {
                    std::thread::sleep(budget - elapsed);
                }
            }
            self.last_redraw_request = Some(Instant::now());
        }
        self.perf.end(Stage::Pace, span);
    }
}

/// §5.14 boot path for the alignment document.
///
/// Precedence: `alignment.json` if present, otherwise a one-time migration
/// from the legacy calibration matrix (`session.projectorCalibration`, or the
/// deprecated `scene.projectorCalibration`), otherwise identity. A file that
/// fails to parse or solve degrades to identity with a warning rather than
/// failing the boot — a projector that starts unaligned is recoverable in
/// thirty seconds; one that refuses to start is not.
fn load_alignment(path: &std::path::Path, legacy: Option<[[f32; 3]; 3]>) -> AlignmentState {
    let from_disk = match alignment::load(path) {
        Ok(doc) => doc,
        Err(err) => {
            log::warn!("ignoring {}: {err:#}", path.display());
            None
        }
    };

    if let Some(doc) = from_disk {
        let points = doc.points.len();
        match AlignmentState::new(doc) {
            Ok(state) => {
                log::info!(
                    "restored alignment {} ({} extra handle{})",
                    path.display(),
                    points,
                    if points == 1 { "" } else { "s" }
                );
                return state;
            }
            Err(err) => log::warn!("ignoring {} (does not solve): {err}", path.display()),
        }
    } else if let Some(m) = legacy {
        // The stored matrix is the old shader's **dest→source** map, while
        // corners are *dest positions of source corners* — so this applies
        // its inverse to the unit square (§3.5).
        match alignment::corners_from_dest_to_source(&m) {
            Some(corners) => {
                let doc = AlignmentDoc {
                    corners,
                    ..AlignmentDoc::default()
                };
                match AlignmentState::new(doc.clone()) {
                    Ok(state) => {
                        if let Err(err) = alignment::save(path, &doc) {
                            log::warn!("migrated alignment could not be written: {err:#}");
                        }
                        log::info!(
                            "migrated projectorCalibration into {} — the session/scene \
                             matrix is now ignored",
                            path.display()
                        );
                        return state;
                    }
                    Err(err) => log::warn!("calibration migration does not solve: {err}"),
                }
            }
            None => log::warn!(
                "projectorCalibration is not invertible — starting from identity alignment"
            ),
        }
    }

    AlignmentState::identity()
}

/// `params[param] = value` on a scene.json layer object.
fn set_param(layer: &mut serde_json::Value, param: &str, value: &serde_json::Value) {
    let params = &mut layer["params"];
    if !params.is_object() {
        *params = serde_json::json!({});
    }
    params[param] = value.clone();
}

/// The directory C5 clip paths resolve against (the scene file's own).
/// The lit photo with the show's region gains baked in; None without any. The masks
/// come from their files: the pack's atlas is freed once it's on the GPU.
fn wall_reflectance(
    pack: &LoadedPack,
    calibration: &crate::wall_model::Calibration,
    lit: &[u8],
    width: u32,
    height: u32,
) -> Option<Vec<u8>> {
    if calibration.region_gain.is_empty() {
        return None;
    }
    let mut masks = Vec::with_capacity(pack.manifest.regions.len());
    for region in &pack.manifest.regions {
        let path = pack.pack_dir.join(&region.mask);
        match image::open(&path) {
            Ok(img) => masks.push((region, img.into_luma8())),
            Err(e) => log::warn!("wall model: mask {} unreadable: {e}", path.display()),
        }
    }
    let named: Vec<_> = masks.iter().map(|(region, mask)| crate::wall_model::RegionMask {
        id: &region.id,
        label: pack.identity.labels.get(&region.id).map(String::as_str).or(region.label.as_deref()),
        mask: mask.as_raw(),
        width: mask.width() as usize,
        height: mask.height() as usize,
    }).collect();
    let mut out = lit.to_vec();
    let missing = calibration.bake_region_gain(&mut out, width, height, &named);
    if !missing.is_empty() {
        log::warn!("{}: region_gain names {missing:?}, not regions of this pack", crate::wall_model::CALIBRATION_FILE);
    }
    Some(out)
}

fn scene_dir(scene_path: &std::path::Path) -> &std::path::Path {
    scene_path.parent().unwrap_or(std::path::Path::new("."))
}

/// A plan's non-fatal build warnings as one `hot_reload` message (logged
/// too, so a headless run shows them).
fn plan_warnings(plan: &PassPlan) -> Option<String> {
    for w in &plan.warnings {
        log::warn!("{w}");
    }
    (!plan.warnings.is_empty()).then(|| plan.warnings.join("; "))
}

/// §5.6 design-leg autosave location: `<scene_dir>/.wzrd/design.scene.json`.
fn design_autosave_path(scene_path: &std::path::Path) -> PathBuf {
    scene_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(".wzrd")
        .join("design.scene.json")
}

/// §5.10 agent mirror: the durable "latest agent-authored scene" artifact.
/// Distinct from the design autosave (crash-recovery snapshot, any actor) —
/// this one is written only on agent-actor applies, so subsequent UI
/// fiddling on the design leg never clobbers it, and a no-UI session still
/// leaves something canonical on disk. Written immediately (not debounced):
/// agent applies are seconds apart, not slider-drag rates.
fn write_agent_mirror(scene_path: &std::path::Path, raw: &str) -> Result<()> {
    let path = scene_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(".wzrd")
        .join("scene_agent_latest.json");
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, raw.as_bytes())?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// Perf PM2: this frame's `timestamp_writes` for `pass`, if GPU timing is
/// on and the frame is sampled.
fn timer_writes(timer: &mut Option<GpuTimer>, pass: GpuPass) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    timer.as_mut().and_then(|t| t.writes(pass))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The effect picker's cost dot reads these fields. An effect is rated from
    /// its own saved verdict, stays unrated until measured, and a built-in is green.
    #[test]
    fn describe_rates_each_effect_alone() {
        let dir = std::env::temp_dir().join(format!("wzrd-cost-cue-{}", std::process::id()));
        for name in ["light", "heavy", "unmeasured"] {
            let fx = dir.join("effects").join(name);
            std::fs::create_dir_all(&fx).unwrap();
            std::fs::write(
                fx.join("shader.wgsl"),
                format!("// {name}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>(mask); }}\n"),
            )
            .unwrap();
            std::fs::write(fx.join("descriptor.json"), r#"{"inputs": []}"#).unwrap();
        }
        let pack = concat!(env!("CARGO_MANIFEST_DIR"), "/perf/packs/fabric7");
        let scene = dir.join("scene.json");
        std::fs::write(&scene, format!(r#"{{"version": 1, "pack": "{pack}", "layers": []}}"#)).unwrap();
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
        let mut core = Core::with_topology(&cli, false).unwrap();

        let key = |name: &str| match core.registry.resolve_named(name).unwrap().kind {
            EffectKind::User { pipeline_key, .. } => pipeline_key,
            _ => unreachable!("{name} is a project effect"),
        };
        let costs = [(key("light"), 1.0), (key("heavy"), 11.0)];
        let mut store = VerdictStore::open(&dir, "test-gpu", 1920, 1080);
        store.record(1.0, costs);
        core.verdicts = Some(store);

        let all = core.describe_effects(None).unwrap();
        let of = |name: &str| {
            let effects = all["effects"].as_array().unwrap();
            effects.iter().find(|e| e["name"] == name).unwrap().clone()
        };
        assert_eq!(of("light")["cost_band"], "green");
        assert_eq!(of("light")["cost_ms"], 2.0);
        assert_eq!(of("heavy")["cost_band"], "orange");
        assert!(of("unmeasured").get("cost_band").is_none());
        assert_eq!(of("tint")["cost_band"], "green");
        assert_eq!(core.describe_effects(Some("heavy")).unwrap()["cost_band"], "orange");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A clip click on design reads the clip-fade master: the old clip stays
    /// loaded beside the new one while it fades, and at 0 s it's a plain cut.
    /// `overlay.set` end to end, as a client sees it: a raw WebSocket against a
    /// windowless engine in the app's two-leg topology, judged from the projector's
    /// own output. Stays up at brightness 0 and across a scene load + TAKE, keeps
    /// its dark pixels dark over a lit layer, and `on: false` gives the picture back.
    #[test]
    fn overlay_over_websocket_survives_the_show_and_reads_on_the_output() {
        use serde_json::json;
        use tungstenite::{connect, Message};

        const W: u32 = 64;
        const H: u32 = 32;
        let dir = std::env::temp_dir().join(format!("wzrd-overlay-ws-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        image::GrayImage::from_pixel(W, H, image::Luma([255])).save(dir.join("a.png")).unwrap();
        std::fs::write(
            dir.join("pack.json"),
            format!(r#"{{"version":1,"projector_resolution":[{W},{H}],"regions":[{{"id":"a","mask":"a.png"}}]}}"#),
        )
        .unwrap();
        // Left half black, right half white.
        image::RgbaImage::from_fn(32, 16, |x, _| image::Rgba(if x < 16 { [0, 0, 0, 255] } else { [255; 4] }))
            .save(dir.join("mark.png"))
            .unwrap();
        let scene = |level: f32| {
            let wgsl = format!("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>(vec3<f32>({level:?}), 1.0); }}");
            json!({"version": 1, "pack": ".", "layers": [
                {"id": "lit", "select": {"region": "a"}, "effect": {"inline": true, "wgsl": wgsl}}
            ]})
            .to_string()
        };
        std::fs::write(dir.join("scene.json"), scene(1.0)).unwrap();

        let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let cli = Cli {
            pack: None,
            scene: dir.join("scene.json"),
            effects: None,
            display: None,
            windowed: false,
            no_osc: true,
            osc_addr: "127.0.0.1:9000".parse().unwrap(),
            ws_addr: Some(addr),
            frame_cap_hz: 0,
            perf: crate::PerfMode::Off,
            gpu_timing: 0,
        };
        let mut core = Core::new(&cli).unwrap();
        if core.init_gpu_offscreen(W, H, None).is_err() {
            eprintln!("no GPU device — skipping");
            return;
        }

        let (want_tx, want_rx) = crossbeam_channel::unbounded::<()>();
        let (got_tx, got_rx) = crossbeam_channel::unbounded::<Vec<u8>>();
        let mark = dir.join("mark.png").to_string_lossy().into_owned();
        let client = std::thread::spawn(move || {
            let (mut ws, _) = connect(format!("ws://{addr}")).expect("connect");
            let mut id = 0;
            let mut call = |method: &str, params: serde_json::Value| -> serde_json::Value {
                id += 1;
                let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
                ws.send(Message::Text(req.to_string())).unwrap();
                loop {
                    let Message::Text(text) = ws.read().unwrap() else { continue };
                    let reply: serde_json::Value = serde_json::from_str(&text).unwrap();
                    if reply["id"] == json!(id) {
                        return reply;
                    }
                }
            };
            // Gray level of output pixel (x, y), a few frames after whatever just changed.
            let level = |x: u32, y: u32| {
                want_tx.send(()).unwrap();
                let px = got_rx.recv().unwrap();
                px[((y * W + x) * 4) as usize]
            };
            let (dark, light, outside) = ((20, 16), (40, 16), (4, 4));

            assert_eq!(level(dark.0, dark.1), 255, "the lit layer before any overlay");

            let on = json!({"on": true, "image": mark, "x": 0.25, "y": 0.25, "size": 0.5, "opacity": 1.0});
            let reply = call("overlay.set", on);
            assert_eq!(reply["result"]["on"], json!(true), "{reply}");
            assert_eq!(reply["result"]["width"], json!(32), "{reply}");
            assert_eq!(level(dark.0, dark.1), 0, "the image's dark half over a lit layer");
            assert_eq!(level(light.0, light.1), 255);
            assert_eq!(level(outside.0, outside.1), 255, "the layer outside its rect");

            let bright = |value: f32| json!({"name": "brightness", "value": value, "leg": "live"});
            assert!(call("master.set", bright(0.0)).get("error").is_none());
            assert_eq!(level(outside.0, outside.1), 0, "brightness 0 took the layer off");
            assert_eq!(level(light.0, light.1), 255, "and left the overlay up");
            assert!(call("master.set", bright(1.0)).get("error").is_none());

            // A new scene through the design leg, then a TAKE. Waits for the new
            // picture outside the rect: this must be judged after the swap.
            let reply = call("scene.load", json!({"json": scene(0.5)}));
            assert!(reply.get("error").is_none(), "{reply}");
            let reply = call("promote", json!({"fade_ms": 0.0, "quantize": "now"}));
            assert!(reply.get("error").is_none(), "{reply}");
            let swapped = Instant::now();
            while level(outside.0, outside.1) == 255 {
                assert!(swapped.elapsed() < Duration::from_secs(10), "TAKE never landed");
            }
            assert_eq!(level(dark.0, dark.1), 0, "the overlay survived scene load + TAKE");
            assert_eq!(level(light.0, light.1), 255);

            // Refused: reports it, and what's on the wall stays.
            let reply = call("overlay.set", json!({"image": "no_such_file.png"}));
            assert!(reply.get("error").is_some(), "{reply}");
            assert_eq!(level(dark.0, dark.1), 0);

            assert!(call("overlay.set", json!({"on": false})).get("error").is_none());
            let (under_dark, under_light) = (level(dark.0, dark.1), level(light.0, light.1));
            assert_eq!(under_dark, under_light, "the scene alone again");
            assert!(under_dark > 100, "not black: {under_dark}");
        });

        let mut settle = 0;
        while !client.is_finished() {
            core.poll_inbound();
            core.pace_frame();
            core.redraw().unwrap();
            if settle == 0 && want_rx.try_recv().is_ok() {
                settle = 4;
            } else if settle > 0 {
                settle -= 1;
                if settle == 0 {
                    let _ = got_tx.send(core.gpu.as_ref().unwrap().read_offscreen_output());
                }
            }
        }
        client.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_design_clip_change_follows_the_clip_fade_master() {
        let dir = std::env::temp_dir().join(format!("wzrd-clip-fade-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, colour) in [("a", [255, 0, 0, 255]), ("b", [0, 0, 255, 255]), ("c", [0, 255, 0, 255])] {
            image::RgbaImage::from_pixel(8, 8, image::Rgba(colour)).save(dir.join(format!("{name}.png"))).unwrap();
        }
        let pack = dir.join("pack");
        std::fs::create_dir_all(&pack).unwrap();
        image::GrayImage::from_pixel(64, 32, image::Luma([255])).save(pack.join("a.png")).unwrap();
        std::fs::write(
            pack.join("pack.json"),
            r#"{"version":1,"projector_resolution":[64,32],"regions":[{"id":"a","mask":"a.png"}]}"#,
        )
        .unwrap();
        let scene_json = |clip: &str| {
            serde_json::json!({
                "version": 1,
                "pack": "pack",
                "layers": [{
                    "id": "c",
                    "select": { "region": "a" },
                    "effect": "videoClip",
                    "params": { "image": { "clip": format!("{clip}.png") } },
                }],
            })
            .to_string()
        };
        let scene = dir.join("scene.json");
        std::fs::write(&scene, scene_json("a")).unwrap();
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
        if core.init_gpu_offscreen(64, 32, None).is_err() {
            eprintln!("no adapter — skipping");
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        let bytes = |core: &Core| core.design.as_ref().unwrap().plan.as_ref().unwrap().image_gpu_bytes();
        core.apply_design_scene(scene_json("a"), "scene", Actor::Ui, None);
        let one_clip = bytes(&core);
        assert!(one_clip > 0);

        core.clip_fade.set_seconds(1000.0);
        core.apply_design_scene(scene_json("b"), "scene", Actor::Ui, None);
        assert_eq!(bytes(&core), 2 * one_clip, "the outgoing clip plays on beside the new one");

        core.clip_fade.set_seconds(0.0);
        core.apply_design_scene(scene_json("c"), "scene", Actor::Ui, None);
        assert_eq!(bytes(&core), one_clip, "0 s is a cut");
        std::fs::remove_dir_all(&dir).ok();
    }
}
