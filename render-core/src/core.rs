//! Host-agnostic engine core.
//!
//! `Core` owns everything the engine *is* — GPU context, pass plan, driver
//! bus, OSC sink, effect registry, file watcher, telemetry bus, WS server —
//! and knows nothing about which windowing crate created the surface it
//! draws to. It receives a `wgpu::SurfaceTarget` (any raw-window-handle
//! carrier) at `init_gpu` time, so the same struct can be driven by:
//!
//! - `WinitHost` (`app.rs`) — the standalone `render-core` binary.
//! - The Tauri app, in-process on its render thread
//!   (`wzrd-app/src-tauri/src/engine.rs`).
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
use serde_json::{json, Value};

use crate::alignment::{self, AlignmentDoc, AlignmentState};
use crate::compositor::{image_jobs_for, resolve_effect_def, BuildExtras, Carry, ImageOpens, PassPlan};
use crate::drivers::{ClipFade, Masters, ParamOverrides, RateGate, SliderBank, Transport, WallCorrection};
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
    FpsAccumulator, FrameCounts, HotReloadEvent, PreviewSampler, ProbeReport,
};
use crate::watch::{ChangeKind, SceneWatcher};
use crate::video::ImageSource;
use crate::warm::{Precompiler, VerdictStore};
use crate::Cli;
use crate::ws;

mod design_apply;
mod gpu_frame;
mod legs;
mod preview;

pub use design_apply::EffectWarm;
pub use legs::Quantize;
pub use preview::{PreviewParams, PreviewSource};
use design_apply::{ApplyStage, PendingDesignApply, WarmState, WARM_HOLD_PREFIX};
pub use legs::LoadPin;
use legs::{DesignMirror, PendingLiveLoad, PromotePhase, TakeSnapshot};
use gpu_frame::{FrameEncoder, Part};
use preview::{FileOpening, FilePreview};

/// A layer thumbnail whose brightest channel is at or under this (of 255) is black:
/// a clip's dark lead-in between shots reads ~1, JPEG ringing on pure black ~0–3.
const BLACK_THUMB_MAX: u8 = 8;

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
    /// What the TAKE in flight sends: design as it stood at the press.
    take: Option<TakeSnapshot>,
    /// A `live.load` whose new clips are opening off the render thread (at most
    /// one: a newer fire supersedes it). The wall plays on meanwhile.
    pending_live: Option<PendingLiveLoad>,
    /// Design's plan being rebuilt as a copy of live (after a TAKE, a pull), its
    /// clips opening off the render thread.
    design_mirror: Option<DesignMirror>,
    /// How long off-thread opens take to land (a running estimate): the lead a
    /// build's opens aim their playheads by, so a stream starts on its frame.
    open_lead_sec: f64,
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
    /// The LED link (`led_out.rs`): its state, shared inline with the RPC
    /// surface, and its GPU tap, built on the first frame the link is on.
    led: Arc<crate::led_out::LedLink>,
    led_tap: Option<crate::led_out::LedTap>,
    probe_overhead_ms: Option<f32>,
    pending_apply: Option<PendingDesignApply>,
    /// Probe steps skipped in a row for want of slack (`probe_has_slack`).
    probe_skips: u8,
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

    /// The clip-fade master, read when a plan replaces another; also the
    /// default TAKE fade (`promote` without `fade_ms`).
    clip_fade: Arc<ClipFade>,
    /// The Wall correction master, read into the final pass every frame.
    wall_correction: Arc<WallCorrection>,
    clip_sound: Arc<crate::clip_sound::ClipSound>,
    /// The surface photos (and the correction's) are on the GPU: `load_preview_photos`.
    wall_photos_loaded: bool,
    /// Native preview rate (host-set, `set_preview_max_hz`; the app's UI
    /// rate) + this frame's verdict. Off in the bench and headless by default.
    preview_gate: RateGate,
    preview_due: bool,
    /// Composites rendered, per leg (the bench reports these as rates).
    composites_live: u64,
    composites_design: u64,
    /// §2.14 frame guard: frames left that encode per part (after an error).
    gpu_isolate_frames: u32,
    /// `gpu_guard::error_count()` last surfaced on `hot_reload`, and when.
    gpu_errors_seen: u64,
    gpu_errors_surfaced_at: Option<Instant>,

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

    /// Session sidecar path (`session.json` next to the scene) + the legacy
    /// calibration matrix loaded from it. `session_calibration` takes precedence
    /// over the deprecated scene.json field as `alignment.json`'s migration
    /// source; `save_session` writes it back unchanged (never updated).
    session_path: PathBuf,
    session_calibration: Option<[[f32; 3]; 3]>,
    scene_calib_warned: bool,
    /// False: nothing operator-side is written back into the scene folder (session
    /// sidecar, alignment, design draft + its restore, agent mirror). The headless
    /// runner turns it off for a scratch scene sitting inside a show folder
    /// (`set_persist`), so a test run can't replace that show's draft.
    persist: bool,
    /// Boot offers the crash-saved design draft back (§5.6). The app's
    /// crash-loop guard turns it off for a restart (§2.14).
    restore_design_draft: bool,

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
    /// A `preview.file` open in flight off the render thread.
    file_opening: Option<FileOpening>,
    /// What the file-preview uniform buffer last received.
    last_file_uniforms: Option<FilePreviewUniforms>,

    // Telemetry emit pacing.
    last_drivers_emit: Instant,
    last_audio_emit: Instant,
    /// The `bakes` payload last sent (sticky, sent on change; checked every 500 ms).
    last_bakes: (Instant, Value),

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
        let clip_fade = ClipFade::new();
        let wall_correction = WallCorrection::new();
        let clip_sound = crate::clip_sound::ClipSound::new();
        let probe_thresholds = ProbeThresholds::new();
        let led = crate::led_out::LedLink::new();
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
                if let Some(seconds) = s.clip_fade {
                    clip_fade.set_seconds(seconds);
                }
                if let Some(mode) = s.clip_fade_mode {
                    clip_fade.set_mode(mode);
                }
                if let Some(strength) = s.wall_correction {
                    wall_correction.set(strength);
                }
                if let Some(volume) = s.clip_sound {
                    clip_sound.restore(volume, s.clip_speaker.clone());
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
            clip_fade: Arc::clone(&clip_fade),
            wall_correction: Arc::clone(&wall_correction),
            clip_sound: Arc::clone(&clip_sound),
            overrides: Arc::clone(&overrides),
            design_sliders: Arc::clone(&design_sliders),
            design_masters: Arc::clone(&design_masters),
            design_overrides: Arc::clone(&design_overrides),
            feed_knobs: feeds.knobs(),
            session_dirty: Arc::clone(&session_dirty),
            probe_thresholds: Arc::clone(&probe_thresholds),
            led: Arc::clone(&led),
            alignment: Arc::clone(&alignment),
            perf: Arc::clone(perf.shared()),
        };
        // Seed the sticky masters channel so late subscribers see the
        // restored values, not defaults.
        bus.emit_masters(rpc::masters_state(&rpc_ctx));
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
            take: None,
            pending_live: None,
            design_mirror: None,
            open_lead_sec: legs::OPEN_LEAD_START_SEC,
            mix: 0.0,
            preview_source: Leg::Design,
            last_deck_emit: Instant::now(),
            probe_thresholds,
            led,
            led_tap: None,
            probe_overhead_ms: None,
            probe_skips: 0,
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
            clip_fade,
            wall_correction,
            clip_sound,
            wall_photos_loaded: false,
            preview_gate: RateGate::default(),
            preview_due: false,
            composites_live: 0,
            composites_design: 0,
            gpu_isolate_frames: 0,
            // Process-wide counter: a restarted engine reports only its own.
            gpu_errors_seen: crate::gpu_guard::error_count(),
            gpu_errors_surfaced_at: None,
            overrides,
            design_sliders,
            design_masters,
            design_overrides,
            design_transport,
            session_path,
            session_calibration,
            scene_calib_warned: false,
            persist: true,
            restore_design_draft: true,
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
            file_opening: None,
            last_file_uniforms: None,
            last_drivers_emit: Instant::now(),
            last_audio_emit: Instant::now(),
            last_bakes: (Instant::now(), Value::Null),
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
                if gpu.timestamps_supported { "gpu" } else { "wall" },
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
                Ok(draft) if draft != raw && self.persist && !self.restore_design_draft => {
                    // §2.14 crash-loop guard: the draft may be what crashed us.
                    // Keep it beside, out of the next boot's way.
                    let kept = autosave.with_file_name("design.scene.crashed.json");
                    let moved = std::fs::rename(&autosave, &kept);
                    log::warn!(
                        "not restoring the design draft after repeated crashes — design starts as \
                         live; the draft is {}",
                        if moved.is_ok() { format!("kept at {}", kept.display()) } else { format!("still at {}", autosave.display()) }
                    );
                }
                Ok(draft) if draft != raw && self.persist => {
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
        self.rebuild_plan_opened(None)?;
        self.transport.set_bpm(self.scene.transport.bpm, 0.0);
        Ok(())
    }

    /// [`Self::rebuild_plan`] with the new images opened already (a fire,
    /// `legs.rs`), as listed under the same carry.
    fn rebuild_plan_opened(&mut self, opened: Option<Vec<(usize, Result<ImageSource>)>>) -> Result<()> {
        let Some(gpu) = self.gpu.as_mut() else {
            return Ok(());
        };
        let started = Instant::now();
        match PassPlan::build_with(
            gpu,
            &self.pack,
            &self.scene,
            &self.registry,
            scene_dir(&self.scene_path),
            self.plan.as_ref().map_or(Carry::Fresh, Carry::Replace),
            BuildExtras { opened, phase: None },
        ) {
            Ok(mut plan) => {
                if let Some(prev) = &mut self.plan {
                    let dir = scene_dir(&self.scene_path);
                    plan.begin_clip_fades(gpu, &self.pack, &self.registry, dir, prev, self.clip_fade.spec(), None, &self.overrides);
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
                // Calibration is now the alignment layer, in `alignment.json`.
                // Both legacy matrix fields (scene.json's and session.json's)
                // are boot-time migration sources only: read once and ignored
                // thereafter. scene.json's is never written; session.json's is
                // carried through `save_session` unchanged.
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
            let raw = self.design_raw();
            if let Some(raw) = raw {
                self.apply_design_scene(raw, "effects", Actor::System, None);
            }
        } else {
            let _ = self.rebuild_plan();
        }
    }

    /// The design leg's scene JSON (the served design state before the leg exists).
    fn design_raw(&self) -> Option<String> {
        self.design.as_ref().map(|d| d.raw.clone()).or_else(|| self.scene_state.get())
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

    /// `scene.load` entry point (render thread). Two-leg:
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

    /// shader-memory P0: an upserted body's parse, for the rescan that loads it.
    pub fn prime_effect_source(&mut self, wgsl: std::sync::Arc<crate::gpu::EffectSource>) {
        self.registry.prime(wgsl);
    }

    /// §5.10 — would writing `def` (an upsert of effect `name`, not yet on disk)
    /// break a layer that runs it? Every layer, stage and master effect on either leg
    /// that runs `name` must still bind its dials on the new definition; `Err` names
    /// each one that wouldn't, and what to do instead, so the upsert can refuse before
    /// it writes anything.
    pub fn check_upsert_fits(&self, name: &str, def: &crate::effects::EffectDef) -> std::result::Result<(), String> {
        let mut legs = vec![(if self.two_leg { "the wall's" } else { "the scene's" }, &self.scene)];
        if let Some(d) = self.design.as_ref() {
            legs.insert(0, ("design", &d.scene));
        }
        let declared: Vec<&str> = def.inputs.iter().map(|i| i.name()).collect();
        let (mut dropped, mut other) = (Vec::new(), Vec::new());
        for (leg, scene) in legs {
            for layer in scene.layers_and_stages().filter(|l| runs_effect(l, name)) {
                let Err(e) = crate::effects::LayerEffect::from_params(def.clone(), &layer.params) else {
                    continue;
                };
                let keys = layer.params.as_object().map(|m| m.keys().filter(|k| !declared.contains(&k.as_str())));
                let missing: Vec<String> = keys.into_iter().flatten().map(|k| format!("{k:?}")).collect();
                let line = if missing.is_empty() {
                    format!("{leg} layer {:?}: {e:#}", layer.id)
                } else {
                    format!("{leg} layer {:?} passes {}", layer.id, missing.join(", "))
                };
                if !dropped.contains(&line) && !other.contains(&line) {
                    if missing.is_empty() { other.push(line) } else { dropped.push(line) }
                }
            }
        }
        if dropped.is_empty() && other.is_empty() {
            return Ok(());
        }
        let mut msg = format!("effect {name:?} not saved (nothing was written):");
        if !dropped.is_empty() {
            msg.push_str(&format!(
                " the new descriptor drops dials a layer still passes ({}; declared now: {declared:?}). Keep every \
                 dial a saved layer passes, and retire one with \"widget\": \"hidden\" (the shader may ignore it): a \
                 deleted dial makes the engine refuse every show that saved it. Or ship the new look under a new effect id.",
                dropped.join("; ")
            ));
        }
        if !other.is_empty() {
            msg.push_str(&format!(" a layer's dials don't fit the new descriptor ({}).", other.join("; ")));
        }
        Err(msg)
    }

    /// §5.10 — after an `effect.upsert` wrote its files: rescan, then re-apply the
    /// design (the operator's draft) only when a design layer runs the effect, so the
    /// new pipeline is probed and the reply carries the verdict (parity with
    /// `scene.load`). An effect nothing in the design runs is saved to the library
    /// and the design is left alone. Layers that fail on their own (not on this
    /// effect) don't turn the reply into an error: the files are written, so the
    /// reply says so and carries their failure as a warning.
    pub fn after_effect_upsert(
        &mut self,
        name: &str,
        actor: Actor,
        reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    ) {
        let changed = self.registry.rescan_disk();
        log::info!("effect {name:?} upserted via RPC ({} pipeline(s) new)", changed.len());
        let target = if self.two_leg { self.design.as_ref().map(|d| &d.scene) } else { Some(&self.scene) };
        let leg = if self.two_leg { "design" } else { "scene" };
        let used = target.is_some_and(|s| s.layers_and_stages().any(|l| runs_effect(&l, name)));
        let broken: Vec<String> = target
            .filter(|_| used)
            .map(|scene| {
                scene
                    .layers_and_stages()
                    .filter(|l| !runs_effect(l, name))
                    .filter_map(|l| {
                        let def = resolve_effect_def(&l, &self.registry);
                        let fit = def.and_then(|def| crate::effects::LayerEffect::from_params(def, &l.params));
                        fit.err().map(|e| format!("layer {:?}: {e:#}", l.id))
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !used || !broken.is_empty() {
            let (summary, note) = if used {
                (format!("effect {name:?} saved; {leg} not re-applied"), format!("saved to the library; the {leg} was not re-applied"))
            } else {
                (format!("effect {name:?} saved (no {leg} layer uses it)"), format!("saved to the library; no {leg} layer uses it"))
            };
            let rev = self.changes.record(&self.bus, actor.as_str(), "effects", summary);
            let mut body = serde_json::json!({
                "ok": true, "name": name, "applied": false, "note": note,
                "epoch": self.changes.epoch(), "rev": rev,
            });
            if !broken.is_empty() {
                body["warnings"] = serde_json::json!([format!(
                    "the {leg} still runs the previous version of {name:?}: other layers fail on their own, so a \
                     re-apply would be refused ({}). Fix those layers; the next {leg} edit then loads the new version",
                    broken.join("; ")
                )]);
            }
            let _ = reply.send(Ok(body));
            return;
        }
        if self.two_leg {
            match self.design_raw() {
                Some(raw) => self.apply_design_scene(raw, &format!("effect:{name}"), actor, Some(reply)),
                None => {
                    let _ = reply.send(Err(format!("effect {name:?} was saved, but there is no design scene to re-apply")));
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
                    serde_json::json!({ "ok": true, "name": name, "applied": true, "epoch": self.changes.epoch(), "rev": rev })
                })
                .map_err(|e| format!("effect {name:?} was saved, but the scene rebuild failed: {e:#}"));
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

    /// One layer of `leg` (the headless single leg either way) rendered alone
    /// with its current params and cropped to the regions it lights, as a
    /// JPEG. Raw light only: no surface photo, no masters, no warp. A clip
    /// shows its last decoded frame, so ask the leg that is rendering: an idle
    /// design leg (the stage on WALL) decodes no clip frames.
    ///
    /// `bypass` (the ids of effects in the layer's chain) takes those effects and
    /// the layer's fader out of the picture: the clip or generator itself
    /// ([`PassPlan::render_layer_raw`]).
    fn layer_jpeg(&mut self, layer: &str, width: Option<u32>, leg: Leg, bypass: Option<&[String]>) -> Result<(Vec<u8>, u32, u32)> {
        let gpu = self.gpu.as_ref().context("no GPU context")?;
        let plan = match (leg, self.design.as_mut()) {
            (Leg::Design, Some(d)) => d.plan.as_mut(),
            _ => self.plan.as_mut(),
        };
        let plan = plan.with_context(|| format!("the {} leg has no plan yet", leg.as_str()))?;
        let shot = match bypass {
            Some(ids) => plan.render_layer_raw(gpu, layer, ids),
            None => plan.render_layer_alone(gpu, layer),
        };
        let (texture, rect) = shot
            .with_context(|| format!("layer {layer:?} draws nothing right now (muted, faded out or picked out)"))?;
        let out = crate::probe::read_jpeg(gpu, &texture, rect, width.unwrap_or(320).clamp(32, 1024))
            .context("thumbnail readback failed")?;
        // A black picture is never the one wanted: a clip between shots or a
        // generator in its dark phase. Refused, so the old picture stays.
        if image::load_from_memory(&out.0).is_ok_and(|img| img.to_rgb8().iter().all(|&c| c <= BLACK_THUMB_MAX)) {
            anyhow::bail!("the frame is black right now (the clip or generator is dark at this moment): retake on a lit frame");
        }
        Ok(out)
    }

    /// `layer.snapshot` — [`Self::layer_jpeg`] returned as base64; the shell
    /// writes it where it belongs (a deck clip's thumbnail).
    pub fn cmd_layer_snapshot(&mut self, layer: &str, width: Option<u32>, leg: Leg, bypass: Option<&[String]>) -> Result<serde_json::Value> {
        use base64::Engine as _;
        let (jpeg, w, h) = self.layer_jpeg(layer, width, leg, bypass)?;
        Ok(serde_json::json!({
            "ok": true,
            "jpeg_b64": base64::engine::general_purpose::STANDARD.encode(jpeg),
            "width": w,
            "height": h,
        }))
    }

    /// `effect.thumbnail` — [`Self::layer_jpeg`] saved as a project effect's
    /// `preview.jpg`: the layer's own effect, or `effect` when that names one of its
    /// chain stages (a deck generator plays as its layer's source stage).
    pub fn cmd_effect_thumbnail(&mut self, layer: &str, effect: Option<&str>, width: Option<u32>) -> Result<serde_json::Value> {
        let scene = match self.design.as_ref() {
            Some(d) => &d.scene,
            None => &self.scene,
        };
        let spec = scene
            .layers
            .iter()
            .find(|b| b.id == layer)
            .with_context(|| format!("no layer {layer:?} in the design scene"))?;
        let staged = effect.and_then(|want| {
            spec.stages.iter().map(|s| &s.effect).find(|e| matches!(e, crate::scene::EffectRef::Named(n) if n == want))
        });
        let crate::scene::EffectRef::Named(name) = staged.unwrap_or(&spec.effect) else {
            anyhow::bail!("layer {layer:?} runs an inline effect — only project effects keep a thumbnail");
        };
        crate::rpc::check_effect_name(name)?;
        let name = name.clone();
        let dir = self
            .effects_dir
            .as_ref()
            .context("no effects directory bound")?
            .join(&name);
        if !dir.join("shader.wgsl").is_file() {
            anyhow::bail!("{name:?} is not a project effect");
        }
        let (jpeg, w, h) = self.layer_jpeg(layer, width, Leg::Design, None)?;
        let path = dir.join("preview.jpg");
        session::write_atomic(&path, &jpeg)?;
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
            for (gid, _) in delta.iter().filter(|(_, m)| m.as_ref().is_none_or(|m| m.is_empty())) {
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
            let parked = self.take.as_mut().and_then(|t| t.candidate.as_mut()).map(|c| &mut c.plan);
            for plan in self.plan.iter_mut().chain(design).chain(parked) {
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
        let parked = self.take.as_mut().and_then(|t| t.candidate.as_mut()).map(|c| &mut c.plan);
        for plan in self.plan.iter_mut().chain(design).chain(parked) {
            plan.surface_landed(gpu);
        }
        self.feeds.surface_landed(gpu);
    }

    /// `<show>/conditioning/maps.json` changed: reload the set, and re-check the
    /// pack's photos + depth and relief maps (the hub rewrites the index right after
    /// either map lands). No plan rebuild: the loads land through [`Self::poll_surface`].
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
            take,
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
        for p in plan.iter().chain(legs::candidate(take)) {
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
        feeds.gc_targets(gpu);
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

    pub fn scene(&self) -> &SceneFile {
        &self.scene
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

    /// The composite's pixel size (the pack's atlas) — what a preview
    /// drawable never needs to exceed.
    pub fn composite_size(&self) -> (u32, u32) {
        (self.pack.atlas_width, self.pack.atlas_height)
    }

    /// Composites rendered so far, `(live, design)`.
    pub fn composites_rendered(&self) -> (u64, u64) {
        (self.composites_live, self.composites_design)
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

    /// Assemble the final-pass uniform for this frame: §5.4 masters, the
    /// §5.6 promote mix, and the §5.14 warp enable + background + test
    /// pattern. Cheap enough to rebuild per presented frame (144 bytes).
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
        .with_wall_correction(self.wall_correction.get(), self.gpu.as_ref().and_then(|g| g.wall_correction_inputs()))
    }

    /// Upload the final-pass uniform when its bytes changed. `redraw` calls it
    /// every frame; the offscreen path only while the LED link is on, whose
    /// tap reads the promote mix from it (no projector pass runs there, so
    /// without this a TAKE made with the output hidden would send a stale mix).
    fn sync_final_uniforms(&mut self) {
        let final_uniforms = self.final_pass_uniforms();
        let Some(gpu) = self.gpu.as_ref() else { return };
        if !self
            .last_final_uniforms
            .is_some_and(|u| bytemuck::bytes_of(&u) == bytemuck::bytes_of(&final_uniforms))
        {
            gpu.write_final_pass(&final_uniforms);
            self.last_final_uniforms = Some(final_uniforms);
        }
    }

    /// The LED link's state (`led.get` / `led.set` reach the same `Arc`).
    pub fn led_link(&self) -> &Arc<crate::led_out::LedLink> {
        &self.led
    }

    /// Someone reads the picture's light: the LED link, or a `light` subscriber.
    fn led_tap_wanted(&self) -> bool {
        self.led.enabled() || self.bus.subscriber_count("light") > 0
    }

    /// One frame of the LED link, after the frame's own submit and the
    /// preview's. Off: one atomic load. On: drain finished readbacks to the
    /// sender and capture this frame (`LedTap::frame`), under a GPU error
    /// scope; an error switches the tap off until the next `led.set`, and the
    /// wall is not affected. `span` is the caller's open perf span.
    fn led_frame(&mut self, span: perf::Span) -> perf::Span {
        if !self.led_tap_wanted() || self.led.tap_failed() {
            return span;
        }
        let span = self.perf.lap(Stage::PreviewPresent, span);
        let Self { gpu, led, led_tap, gpu_timer, masters, bus, .. } = self;
        let Some(gpu) = gpu.as_ref() else { return span };
        let masters = (masters.brightness(), masters.saturation());
        let ((), error) = crate::gpu_guard::scope(&gpu.device, || {
            let tap = led_tap.get_or_insert_with(|| crate::led_out::LedTap::new(gpu));
            tap.frame(gpu, led, masters, || timer_writes(gpu_timer, GpuPass::LedOut), |level| bus.emit_light(level));
        });
        if let Some(e) = error {
            let message = gpu.guard.scoped("led tap", e);
            log::error!("led link: the colour tap is off until the next led.set: {message}");
            self.led.fail_tap();
            self.led_tap = None;
        }
        self.perf.lap(Stage::LedOut, span)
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
            take,
            promote,
            feeds,
            clip_fade,
            clip_sound,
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
        // §5.6 while a TAKE fades in, the design composite shows what it sends
        // (`legs::design_slot`) under the controls of the press.
        let fading = matches!(promote, PromotePhase::Ramping { .. });
        let (pressed, parked) = match take.as_mut() {
            Some(t) if fading => (Some(&t.design), t.candidate.as_mut().map(|c| &mut c.plan)),
            _ => (None, None),
        };
        let own = (&**design_sliders, design_masters.audio_listen(), &**design_overrides);
        let press = pressed.map(|c| (&c.sliders, c.masters.audio_listen, &c.overrides));
        if let Some(p) = design.as_mut().and_then(|d| d.plan.as_mut()) {
            let ((sliders, listen, overrides), upload) = match (press, parked.is_some()) {
                (Some(c), false) => (c, render_design),
                (Some(_), true) => (own, false),
                (None, _) => (own, render_design),
            };
            let ctx = design_transport.frame_context(audio_state, sliders, listen);
            p.tick(gpu, &ctx, overrides, upload);
        }
        if let (Some(p), Some((sliders, listen, overrides))) = (parked, press) {
            let ctx = design_transport.frame_context(audio_state, sliders, listen);
            p.tick(gpu, &ctx, overrides, render_design);
        }
        let span = perf.lap(Stage::TickDesign, span);
        // After the legs (their readers' draw flags are this frame's), on live's
        // clock, so the speed master, tempo and audio listen all apply.
        let ctx = transport.frame_context(audio_state, sliders, masters.audio_listen());
        let slot = match take.as_ref().and_then(|t| t.candidate.as_ref()) {
            Some(c) if fading => Some(&c.plan),
            _ => design.as_ref().and_then(|d| d.plan.as_ref()),
        };
        // The wall's clips are heard; during a TAKE's fade, already those it brings.
        let heard = match (take.as_ref().filter(|_| fading), slot) {
            (Some(t), Some(p)) => Some((p, &t.design.overrides, design_masters.speed())),
            _ => plan.as_ref().map(|p| (p, &**overrides, masters.speed())),
        };
        if let Some((plan, overrides, speed)) = heard {
            clip_sound.tick(speed, masters.brightness() <= 0.001, |visit| plan.playing_clips(overrides, visit));
        }
        let legs = feeds::Legs {
            live: plan.as_ref(),
            live_rendered: render_live,
            design: slot,
            design_rendered: render_design,
        };
        let bar = (transport.beats() / 4.0).floor().max(0.0) as u64;
        feeds.tick(gpu, &ctx, legs, bar, clip_fade.mode(), bus);
        perf.end(Stage::TickFeeds, span);
        if self.clip_sound.status_changed() {
            self.bus.emit_masters(rpc::masters_state(&self.rpc_ctx));
        }
    }

    /// Hand the rendered (or fed) legs' consumed clip staging slots back to
    /// their decoders, then fire completed map callbacks with **one**
    /// non-blocking poll for the frame (an idle leg consumed nothing).
    fn after_submit_legs(&mut self, live_rendered: bool, design_rendered: bool) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let mut clips = false;
        if live_rendered {
            if let Some(p) = self.plan.as_mut() {
                clips |= p.after_submit();
            }
        }
        if design_rendered {
            if let Some(p) = legs::design_slot(&self.promote, &mut self.take, &mut self.design) {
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
        self.load_wall_photos_on_demand();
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
        self.tick_legs(true, design_demand.render);

        // 3) Final pass uniforms: live × design lerped by the promote mix →
        //    masters → alignment warp. Brightness/saturation refresh per
        //    presented frame so a master move lands next frame.
        self.sync_final_uniforms();
        let isolate = self.gpu_frame_isolating();
        let gpu = self.gpu.as_ref().expect("checked above");
        let plan = self.plan.as_mut().expect("promote keeps a live plan");
        let span = self.perf.begin();
        // §2.14 frame guard: one encoder + scope normally, one per part while
        // isolating a GPU error.
        let mut fe = FrameEncoder::new(gpu, isolate, "frame encoder");
        let timer = &mut self.gpu_timer;
        let (alignment, feeds) = (&self.alignment, &mut self.feeds);
        let _ = fe.part(Part::Pre, |encoder| {
            // Perf PM2: the previous frame's timestamps resolve here — every
            // pass of that frame has been submitted by now.
            if let Some(t) = timer.as_mut() {
                t.encode_resolve(encoder);
            }
            // 0) §5.14 warp bake — edit-triggered, not per frame, and encoded
            //    into this frame's commands so it costs no extra submit. The
            //    dirty flags are consumed *after* the swapchain frame is in
            //    hand, so a `AcquireError` bail-out can't swallow a pending
            //    rebake (a dropped frame re-arms it below).
            encode_warp_bake_if_dirty(gpu, alignment, encoder, timer);
            // shader-memory P2: one bake tile for the whole engine (≤ 2 ms of GPU).
            gpu.bakes.encode_step(gpu, encoder, timer);
            // Feeds first: both legs' readers sample what this draws.
            feeds.encode(gpu, encoder, timer);
        });
        // 1) Live leg → live composite (clip uploads first, same encoder).
        let live = gpu_frame::guarded_leg(&mut fe, Part::Live, plan, &gpu.composite_view, timer, GpuPass::CompositeLive);
        if live.drawn {
            self.composites_live += 1;
        }
        // 2) Design leg → design composite, only on the frames something
        //    samples it; between them a clip leg is fed its playhead. An idle
        //    design leg asks its clips for nothing, so they decode nothing.
        let mut design = gpu_frame::LegOutcome::default();
        let mut design_fed = false;
        if design_demand.render {
            let slot = legs::design_slot(&self.promote, &mut self.take, &mut self.design);
            if let (Some(p), Some(view)) = (slot, gpu.design_view.as_ref()) {
                design = gpu_frame::guarded_leg(&mut fe, Part::Design, p, view, timer, GpuPass::CompositeDesign);
                if design.drawn {
                    self.composites_design += 1;
                }
            }
        } else if design_demand.feed {
            if let Some(p) = legs::design_slot(&self.promote, &mut self.take, &mut self.design) {
                p.feed_clips();
                design_fed = true;
            }
        }
        // 3) Final pass → swapchain.
        let final_ok = fe
            .part(Part::Final, |encoder| gpu.encode_final(encoder, frame.view(), timer_writes(timer, GpuPass::Final)))
            .is_ok();
        let finished = fe.finish();
        let span = self.perf.lap(Stage::Encode, span);
        // A GPU-timed frame runs alone on the GPU (window only — offscreen
        // drained in `acquire`). A wait, so it's charged to `acquire`.
        let span = if gpu.drain_before_timed_submit(timed) {
            self.perf.lap(Stage::Acquire, span)
        } else {
            span
        };
        let submitted = finished.submit();
        gpu.bakes.after_submit();
        let span = self.perf.lap(Stage::Submit, span);
        if submitted.dropped || !final_ok {
            // Nothing of this frame ran (or nothing reached the drawable):
            // the wall keeps the last presented frame instead of garbage.
            drop(frame);
            gpu.redo_warp_bake();
            crate::gpu_guard::note_frame_dropped();
        } else {
            gpu.present(frame, submitted.index);
        }
        if submitted.isolate {
            self.gpu_isolate_frames = gpu_frame::ISOLATE_FRAMES;
        }
        let span = self.perf.lap(Stage::Present, span);
        self.perf.after_submit();
        self.after_submit_legs(live.encoded, design.encoded || design_fed);
        self.note_gpu_outcomes(&live, &design);
        if let Some(t) = self.gpu_timer.as_mut() {
            t.after_submit(&mut self.perf);
        }
        let span = self.perf.lap(Stage::Submit, span);

        self.present_preview();
        let span = self.led_frame(span);
        if let Some(t) = self.gpu_timer.as_mut() {
            t.end_frame(&mut self.perf);
        }
        let span = self.perf.lap(Stage::PreviewPresent, span);
        let counts = self.frame_counts();
        self.fps.mark(&self.bus, counts, true);
        let span = self.perf.lap(Stage::Telemetry, span);
        // Demand-gated capture: the JPEG readback path only runs when
        // someone actually subscribes to the `preview` channel (external
        // clients: `get_preview`, the browser build, remote operators).
        let fresh = self.jpeg_source_fresh(live.drawn, design.drawn);
        self.capture_preview_jpeg(jpeg_subscribed, fresh);
        self.perf.end(Stage::PreviewJpeg, span);
        self.perf.end_frame(true, self.changes.rev());
        Ok(())
    }

    /// One frame with no swapchain interaction — used while occluded so the
    /// composites (and therefore the operator preview) keep updating without
    /// the render thread blocking on the throttled window. No final (projector)
    /// pass runs here; the warp LUT still rebakes when the program-view preview
    /// reads it, and the preview applies each leg's masters and the Wall
    /// correction itself (`preview_uniforms`).
    pub fn render_offscreen_frame(&mut self) {
        let span = self.perf.enter();
        self.step_clocks();
        self.perf.end(Stage::TickLive, span);
        if self.gpu.is_none() || self.plan.is_none() {
            return;
        }
        self.preview_due = self.preview_is_due();
        let jpeg_subscribed = self.bus.subscriber_count("preview") > 0;
        let design_demand = self.design_demand(jpeg_subscribed);
        let live_demand = self.live_demand_occluded(jpeg_subscribed);
        self.tick_legs(live_demand, design_demand.render);
        // No projector pass here, but the LED tap reads the same uniform.
        if self.led_tap_wanted() {
            self.sync_final_uniforms();
        }
        let isolate = self.gpu_frame_isolating();
        let mut live = gpu_frame::LegOutcome::default();
        let mut design = gpu_frame::LegOutcome::default();
        let mut design_fed = false;
        let span = self.perf.begin();
        {
            let gpu = self.gpu.as_ref().expect("checked above");
            let plan = self.plan.as_mut().expect("checked above");
            // Same timed-frame isolation as `redraw` (no vsync here, so the
            // wait is all GPU tail).
            let timed = self.gpu_timer.as_ref().is_some_and(GpuTimer::recording);
            let mut fe = FrameEncoder::new(gpu, isolate, "offscreen frame encoder");
            let timer = &mut self.gpu_timer;
            let (alignment, feeds) = (&self.alignment, &mut self.feeds);
            // The program-view preview (Align) reads the warp LUT, so alignment
            // edits must rebake it even while the projector is buried.
            let warp = self.preview_visible && self.preview_params.program;
            let _ = fe.part(Part::Pre, |encoder| {
                if let Some(t) = timer.as_mut() {
                    t.encode_resolve(encoder);
                }
                if warp {
                    encode_warp_bake_if_dirty(gpu, alignment, encoder, timer);
                }
                // Bakes move on whatever the output does: a buried projector still has a wall.
                gpu.bakes.encode_step(gpu, encoder, timer);
                feeds.encode(gpu, encoder, timer);
            });
            // Nothing presents the live composite while buried: it renders
            // only for a preview / JPEG consumer (`live_demand_occluded`).
            if live_demand {
                live = gpu_frame::guarded_leg(&mut fe, Part::Live, plan, &gpu.composite_view, timer, GpuPass::CompositeLive);
            }
            if design_demand.render {
                let slot = legs::design_slot(&self.promote, &mut self.take, &mut self.design);
                if let (Some(p), Some(view)) = (slot, gpu.design_view.as_ref()) {
                    design = gpu_frame::guarded_leg(&mut fe, Part::Design, p, view, timer, GpuPass::CompositeDesign);
                }
            } else if design_demand.feed {
                if let Some(p) = legs::design_slot(&self.promote, &mut self.take, &mut self.design) {
                    p.feed_clips();
                    design_fed = true;
                }
            }
            let finished = fe.finish();
            let span = self.perf.lap(Stage::Encode, span);
            let span = if gpu.drain_before_timed_submit(timed) {
                self.perf.lap(Stage::Acquire, span)
            } else {
                span
            };
            let submitted = finished.submit();
            gpu.bakes.after_submit();
            if submitted.dropped {
                gpu.redo_warp_bake();
                crate::gpu_guard::note_frame_dropped();
            }
            if submitted.isolate {
                self.gpu_isolate_frames = gpu_frame::ISOLATE_FRAMES;
            }
            self.perf.end(Stage::Submit, span);
        }
        let span = self.perf.begin();
        self.perf.after_submit();
        self.after_submit_legs(live.encoded, design.encoded || design_fed);
        self.note_gpu_outcomes(&live, &design);
        if let Some(t) = self.gpu_timer.as_mut() {
            t.after_submit(&mut self.perf);
        }
        let span = self.perf.lap(Stage::Submit, span);
        // The native preview keeps presenting while the projector window is
        // buried — that's the whole point of the occluded path.
        self.present_preview();
        let span = self.led_frame(span);
        if let Some(t) = self.gpu_timer.as_mut() {
            t.end_frame(&mut self.perf);
        }
        let span = self.perf.lap(Stage::PreviewPresent, span);
        let counts = self.frame_counts();
        self.fps.mark(&self.bus, counts, false);
        let span = self.perf.lap(Stage::Telemetry, span);
        let fresh = self.jpeg_source_fresh(live.drawn, design.drawn);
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
    /// `bakes` (sticky): the layers whose bake was refused, per leg, so the desk can say
    /// why one stays dark (shader-memory P2). Sent only when the list changes.
    fn emit_bakes(&mut self) {
        let leg = |plan: Option<&PassPlan>| plan.map(PassPlan::bake_refusals).unwrap_or_default();
        let payload = json!({
            "live": leg(self.plan.as_ref()),
            "design": leg(self.design.as_ref().and_then(|d| d.plan.as_ref())),
        });
        if payload != self.last_bakes.1 {
            self.bus.emit("bakes", payload.clone());
        }
        self.last_bakes = (Instant::now(), payload);
    }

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
                    bpm: self.audio_state.bpm(),
                });
            }
            // Musical clock for the UI's beat lamps + BPM readout, both legs
            // (their grids can drift while design speed differs).
            if self.bus.subscriber_count("transport") > 0 {
                self.bus.emit("transport", self.transport_json());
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

        if self.last_bakes.0.elapsed() >= Duration::from_millis(500) {
            self.emit_bakes();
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
                led: {
                    let (status, detail) = self.led.cell();
                    ConnectivityCell { status: status.into(), detail }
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
        self.poll_file_preview();
        // Fires and design mirrors whose clips finished opening build here,
        // before acquire, in the vsync slack.
        self.land_opens();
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
        // At most one slice per iteration, and none while the last frame left
        // no room for it (perf-monitor §5).
        if self.probe_has_slack() {
            if matches!(self.pending_apply, Some(PendingDesignApply { stage: ApplyStage::Probing(_), .. })) {
                self.perf.note_probe_step();
            }
            self.step_probe();
        }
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

    /// Turn write-back into the scene folder off (or on); see `persist`. Call
    /// before the GPU comes up: the design-draft restore runs then.
    pub fn set_persist(&mut self, on: bool) {
        self.persist = on;
    }

    /// Whether boot offers the crash-saved design draft back (default on).
    /// Set before `init_gpu`.
    pub fn set_restore_design_draft(&mut self, on: bool) {
        self.restore_design_draft = on;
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
        if !self.persist {
            self.alignment.clear_persist_dirty();
            return Ok(None);
        }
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
        if !self.persist {
            return;
        }
        let Some(design) = self.design.as_mut() else { return };
        let Some(dirty_at) = design.autosave_dirty_at else { return };
        if dirty_at.elapsed() < Duration::from_secs(2) {
            return;
        }
        design.autosave_dirty_at = None;
        let path = design_autosave_path(&self.scene_path);
        match session::write_atomic(&path, design.raw.as_bytes()) {
            Ok(()) => log::debug!("design draft autosaved to {}", path.display()),
            Err(e) => log::warn!("design autosave failed: {e:#}"),
        }
    }

    /// §5.3 — write the session sidecar now. Clears the dirty stamp first so
    /// a change racing the write just re-dirties and gets the next debounce.
    pub fn save_session(&mut self) -> Result<PathBuf> {
        self.session_dirty.store(0, Ordering::Relaxed);
        if !self.persist {
            return Ok(self.session_path.clone());
        }
        let mut file = SessionFile {
            version: crate::session::SESSION_VERSION,
            projector_calibration: self.session_calibration,
            masters: Some(self.masters.snapshot()),
            clip_fade: Some(self.clip_fade.seconds()),
            clip_fade_mode: Some(self.clip_fade.mode()),
            wall_correction: Some(self.wall_correction.get()),
            clip_sound: Some(self.clip_sound.volume()),
            clip_speaker: self.clip_sound.speaker(),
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

    /// Runtime-spike hook (`WZRD_SPIKE=validation` / `validation_design`): one
    /// deliberately invalid command in the live leg's next frame (the frame
    /// guard drops one frame, the engine stays up), or in every frame of the
    /// design plan until it is replaced (the guard rejects it: the design leg
    /// holds its last frame, the wall plays on). Never in a show.
    pub fn spike_gpu_validation(&mut self, design: bool) {
        let plan = if design {
            self.design.as_mut().and_then(|d| d.plan.as_mut())
        } else {
            self.plan.as_mut()
        };
        match plan {
            Some(p) => {
                log::warn!("SPIKE: invalid GPU command in the {} leg", if design { "design" } else { "live" });
                p.spike_invalid = if design { u32::MAX } else { 1 };
            }
            None => log::warn!("SPIKE: no plan on that leg — nothing injected"),
        }
    }

    /// The GPU device is gone (§2.14): the host restarts the engine (the app)
    /// or exits (headless). Every later GPU call is a no-op.
    pub fn gpu_lost(&self) -> Option<String> {
        self.gpu.as_ref()?.guard.lost()
    }

    /// The frame guard's error handling (tests switch strict mode off).
    pub fn gpu_guard(&self) -> Option<&crate::gpu_guard::GpuGuard> {
        self.gpu.as_ref().map(|g| &*g.guard)
    }

    /// §2.14: does this frame encode per part? After an error for
    /// `ISOLATE_FRAMES`, and while any plan it may draw is rejected.
    fn gpu_frame_isolating(&mut self) -> bool {
        if self.gpu_isolate_frames > 0 {
            self.gpu_isolate_frames -= 1;
            return true;
        }
        gpu_frame::rejected(self.plan.as_ref())
            || gpu_frame::rejected(self.design.as_ref().and_then(|d| d.plan.as_ref()))
            || gpu_frame::rejected(legs::candidate(&self.take))
    }

    /// Say what the frame guard did: a newly rejected leg, a recovered one,
    /// and (at most every 2 s) any other GPU error, all on `hot_reload`
    /// (target `"gpu"`), so a swallowed error is never a silent one.
    fn note_gpu_outcomes(&mut self, live: &gpu_frame::LegOutcome, design: &gpu_frame::LegOutcome) {
        for (leg, outcome) in [("live", live), ("design", design)] {
            if let Some(message) = &outcome.rejected {
                log::error!(
                    "{leg} leg: the GPU refused this plan's commands — the leg holds its last good \
                     frame and retries every {} s: {message}",
                    gpu_frame::RETRY.as_secs()
                );
                self.emit_hot(
                    "gpu",
                    false,
                    0.0,
                    Some(format!("{leg} leg frozen: the GPU refused its plan — {message}")),
                    None,
                    Actor::System,
                );
                self.gpu_errors_seen = crate::gpu_guard::error_count();
                self.gpu_errors_surfaced_at = Some(Instant::now());
            }
            if outcome.recovered {
                log::info!("{leg} leg: the GPU accepts its plan again");
            }
        }
        let count = crate::gpu_guard::error_count();
        if count == self.gpu_errors_seen
            || self.gpu_errors_surfaced_at.is_some_and(|t| t.elapsed() < Duration::from_secs(2))
        {
            return;
        }
        let new = count - self.gpu_errors_seen;
        self.gpu_errors_seen = count;
        self.gpu_errors_surfaced_at = Some(Instant::now());
        let last = crate::gpu_guard::last_message().unwrap_or_default();
        self.emit_hot(
            "gpu",
            false,
            0.0,
            Some(format!("{new} GPU error(s), the engine kept running — {last}")),
            None,
            Actor::System,
        );
    }

    /// Step-2 runtime-spike hook: forcibly destroy the wgpu device to
    /// simulate a mid-show device loss. The device-lost callback flags it
    /// ([`Self::gpu_lost`]) and the host restarts the engine — used to prove
    /// crash containment + state integrity, never in a show.
    pub fn spike_force_device_loss(&self) {
        if let Some(gpu) = self.gpu.as_ref() {
            log::warn!("SPIKE: forcing wgpu device destroy (simulated device loss)");
            gpu.device.destroy();
        }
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

    /// Whether this iteration may run a probe slice. A slice whose expected cost
    /// (the render thread's time on the wall clock, the GPU's with timestamps)
    /// doesn't fit what the last frame left of the output's budget waits a
    /// frame, at most [`probe::MAX_PROBE_SKIPS`] in a row so a heavy probe still ends.
    /// No session in flight, no perf record or no estimate yet: run.
    fn probe_has_slack(&mut self) -> bool {
        let session = match &self.pending_apply {
            Some(PendingDesignApply { stage: ApplyStage::Probing(s), .. }) => Some(s),
            Some(_) => None,
            None => self.warm.session.as_ref(),
        };
        let Some((cost_ms, on_gpu)) = session.and_then(|s| s.next_step_cost()) else {
            self.probe_skips = 0;
            return true;
        };
        let budget_ms = self.probe_thresholds.frame_budget_ms();
        let used_ms = if on_gpu { self.perf.gpu_without_probe_latest_ms() } else { self.perf.last_work_without_probe_ms() };
        let Some(used_ms) = used_ms else { return true };
        if cost_ms <= budget_ms - used_ms || self.probe_skips >= probe::MAX_PROBE_SKIPS {
            self.probe_skips = 0;
            true
        } else {
            self.probe_skips += 1;
            false
        }
    }

    /// The output display's refresh rate, when the host knows it: the probe's
    /// refuse limit (two frames, while the operator hasn't set one) and its slack
    /// check follow the frame period instead of assuming 60 Hz.
    pub fn set_output_refresh_hz(&self, hz: f64) {
        if hz.is_finite() && hz > 0.0 {
            self.probe_thresholds.set_frame_budget_ms((1000.0 / hz) as f32);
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

/// The directory C5 clip paths resolve against (the scene file's own).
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
    scene_dir(scene_path).join(".wzrd").join("design.scene.json")
}

/// §5.10 agent mirror: the durable "latest agent-authored scene" artifact.
/// Distinct from the design autosave (crash-recovery snapshot, any actor) —
/// this one is written only on agent-actor applies, so subsequent UI
/// fiddling on the design leg never clobbers it, and a no-UI session still
/// leaves something canonical on disk. Written immediately (not debounced):
/// agent applies are seconds apart, not slider-drag rates.
fn write_agent_mirror(scene_path: &std::path::Path, raw: &str) -> Result<()> {
    let path = scene_dir(scene_path).join(".wzrd").join("scene_agent_latest.json");
    session::write_atomic(&path, raw.as_bytes())
}

/// §5.14 — refill the warp LUT when an alignment edit (or a reallocation)
/// left it stale. Edit-triggered, never per frame; the dirty flag is consumed
/// here, after the frame is in hand, so a skipped frame can't swallow it.
fn encode_warp_bake_if_dirty(
    gpu: &GpuContext,
    alignment: &AlignmentState,
    encoder: &mut wgpu::CommandEncoder,
    timer: &mut Option<GpuTimer>,
) {
    if alignment.take_render_dirty() || gpu.warp_needs_bake() {
        gpu.write_warp_uniforms(&alignment.bake_uniforms());
        gpu.encode_warp_bake(encoder, timer_writes(timer, GpuPass::WarpBake));
    }
}

/// One leg's frame into `view`: clip uploads, chain stages, then the layer passes.
fn encode_leg(
    plan: &mut PassPlan,
    gpu: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    timer: &mut Option<GpuTimer>,
    pass: GpuPass,
) {
    plan.encode_uploads(gpu, encoder);
    plan.encode_stages(gpu, encoder, timer);
    plan.encode_picture(gpu, encoder, view, timer, pass);
    if plan.spike_invalid > 0 {
        // `WZRD_SPIKE=validation`: an unaligned clear — a validation error
        // that invalidates this encoder, like a real bad bind group would.
        if plan.spike_invalid != u32::MAX {
            plan.spike_invalid -= 1;
        }
        encoder.clear_buffer(&gpu.final_buffer, 1, None);
    }
}

/// Perf PM2: this frame's `timestamp_writes` for `pass`, if GPU timing is
/// on and the frame is sampled.
fn timer_writes(timer: &mut Option<GpuTimer>, pass: GpuPass) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    timer.as_mut().and_then(|t| t.writes(pass))
}

/// Does this layer (or stage, or master effect) run the library effect `name`?
fn runs_effect(layer: &crate::scene::LayerSpec, name: &str) -> bool {
    matches!(&layer.effect, crate::scene::EffectRef::Named(n) if n == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Land every apply, fire and design copy whose images are opening off the
    /// render thread (a test has no frame loop to wait across).
    fn settle(core: &mut Core) {
        let t0 = Instant::now();
        loop {
            core.step_probe();
            core.land_opens();
            let opening = matches!(core.pending_apply, Some(PendingDesignApply { stage: ApplyStage::Opening { .. }, .. }));
            if !opening && core.pending_live.is_none() && !core.design_mirror.as_ref().is_some_and(|m| m.due) {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(5), "images never finished opening");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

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
        let costs = [(key("light"), 0.25), (key("heavy"), 4.875)];
        let mut store = VerdictStore::open(&dir, "test-gpu", 1920, 1080, "gpu");
        store.record(0.125, costs);
        core.verdicts = Some(store);

        let all = core.describe_effects(None).unwrap();
        let of = |name: &str| {
            let effects = all["effects"].as_array().unwrap();
            effects.iter().find(|e| e["name"] == name).unwrap().clone()
        };
        assert_eq!(of("light")["cost_band"], "green");
        assert_eq!(of("light")["cost_ms"], 0.375);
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

    /// A cue cuts on the draft whatever the clip-fade master says (it is the
    /// operator's view); the wall's own clip change (`live.load`) fades over it,
    /// and so does its mirror on the draft (a fire, an auto-play step), so PREVIEW
    /// shows the wall's transition.
    #[test]
    fn a_cue_cuts_and_a_wall_change_fades_on_both_legs() {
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
        settle(&mut core);
        let one_clip = bytes(&core);
        assert!(one_clip > 0);

        core.clip_fade.set_seconds(1000.0);
        core.apply_design_scene(scene_json("b"), "scene", Actor::Ui, None);
        settle(&mut core);
        assert_eq!(bytes(&core), one_clip, "the draft cuts: the clip-fade master is the wall's");

        // The wall: a live.load clip change keeps the outgoing clip over the master.
        let live_bytes = |core: &Core| core.plan.as_ref().unwrap().image_gpu_bytes();
        assert_eq!(live_bytes(&core), one_clip);
        let (tx, rx) = crossbeam_channel::unbounded();
        core.cmd_live_load(scene_json("c"), vec![("c".into(), "@bypass".into(), Some(1.0))], tx);
        settle(&mut core);
        let reply = rx.try_recv().expect("live.load replied");
        assert!(reply.is_ok(), "{reply:?}");
        assert_eq!(core.overrides.get("c", "@bypass"), Some(1.0), "a load's pins land with its plan");
        assert_eq!(live_bytes(&core), 2 * one_clip, "the wall's outgoing clip plays on beside the new one");

        // Its mirror on the draft (the app writes every wall change there too) fades like the wall.
        core.apply_design_scene(scene_json("c"), "scene", Actor::Ui, None);
        settle(&mut core);
        assert_eq!(bytes(&core), 2 * one_clip, "the draft follows the wall's fade");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// §5.6 TAKE sends what design held at the press. During the wait for the bar
    /// line, a draft edit (a scene apply, a pin, a knob, a design-only master)
    /// lands on design at once and never reaches the wall; what is played on the
    /// wall meanwhile (a live pin, a master both legs got) stays on the wall.
    #[test]
    fn a_take_sends_the_draft_as_it_was_at_the_press() {
        let dir = std::env::temp_dir().join(format!("wzrd-take-press-{}", std::process::id()));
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
        core.clip_fade.set_seconds(0.0);
        let land = |core: &mut Core| {
            let t0 = Instant::now();
            while !matches!(core.promote, PromotePhase::Idle) {
                assert!(t0.elapsed() < Duration::from_secs(5), "TAKE never landed");
                core.redraw().unwrap();
            }
        };
        let design_raw = |core: &Core| core.design.as_ref().unwrap().raw.clone();

        // The press: design holds b, a pin, a knob and a master of its own.
        core.apply_design_scene(scene_json("b"), "scene", Actor::Ui, None);
        settle(&mut core);
        core.design_overrides.set("c", "gain", 0.5);
        core.design_sliders.set("k", 0.25);
        core.design_masters.set("brightness", 0.8).unwrap();
        core.cmd_promote(0.0, Quantize::Bar).unwrap();
        assert!(matches!(core.promote, PromotePhase::Pending { .. }));
        assert!(legs::candidate(&core.take).is_none(), "no edit yet: nothing parked, nothing built");

        // The wait: draft edits after the press land on design at once…
        let (tx, rx) = crossbeam_channel::bounded(1);
        core.apply_design_scene(scene_json("c"), "scene", Actor::Agent, Some(tx));
        settle(&mut core);
        assert!(rx.try_recv().unwrap().is_ok(), "the reply doesn't wait for the TAKE");
        assert_eq!(design_raw(&core), scene_json("c"), "design stays editable");
        assert!(legs::candidate(&core.take).is_some(), "the press's plan is parked for the TAKE");
        core.redraw().unwrap();
        core.design_overrides.set("c", "gain", 0.9);
        core.design_sliders.set("k", 0.75);
        core.design_masters.set("brightness", 0.3).unwrap();
        // …and the wall played: a live pin (the UI also writes it to the draft)
        // and a master the panel writes to both legs.
        core.overrides.set("c", "@opacity", 0.4);
        core.design_overrides.set("c", "@opacity", 0.4);
        core.masters.set("saturation", 0.5).unwrap();
        core.design_masters.set("saturation", 0.5).unwrap();

        // A re-press changes the timing, not what goes.
        core.cmd_promote(0.0, Quantize::Now).unwrap();
        land(&mut core);

        assert_eq!(core.live_scene_state.get().as_deref(), Some(scene_json("b").as_str()));
        assert_eq!(core.overrides.get("c", "gain"), Some(0.5));
        assert_eq!(core.sliders.get("k"), Some(0.25));
        assert_eq!(core.masters.brightness(), 0.8);
        assert_eq!(core.overrides.get("c", "@opacity"), Some(0.4), "a pin played on the wall stays");
        assert_eq!(core.masters.saturation(), 0.5, "so does a master moved during the wait");
        // Design kept its own edits and its own plan.
        assert_eq!(design_raw(&core), scene_json("c"));
        assert!(core.design.as_ref().unwrap().plan.is_some());
        assert_eq!(core.design_overrides.get("c", "gain"), Some(0.9));
        assert_eq!(core.design_sliders.get("k"), Some(0.75));
        assert_eq!(core.design_masters.brightness(), 0.3);
        // On the projector: b (blue), not the green edit.
        core.masters.set("saturation", 1.0).unwrap();
        for _ in 0..3 {
            core.redraw().unwrap();
        }
        let px = core.gpu.as_ref().unwrap().read_offscreen_output();
        let at = (16 * 64 + 32) * 4;
        assert!(px[at + 1] < 30 && px[at].max(px[at + 2]) > 100, "the wall shows b: {:?}", &px[at..at + 4]);

        // An edit during the fade itself: the fade keeps showing the press (c, green
        // over the wall's blue), the red edit stays on design.
        core.cmd_promote(400.0, Quantize::Now).unwrap();
        core.redraw().unwrap();
        core.apply_design_scene(scene_json("a"), "scene", Actor::Ui, None);
        settle(&mut core);
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(200) {
            core.redraw().unwrap();
        }
        let px = core.gpu.as_ref().unwrap().read_offscreen_output();
        assert!(px[at + 1] > 40, "mid-fade: c is fading in: {:?}", &px[at..at + 4]);
        assert!(px[at].min(px[at + 2]) < 30, "and the red edit isn't: {:?}", &px[at..at + 4]);
        land(&mut core);
        assert_eq!(core.live_scene_state.get().as_deref(), Some(scene_json("c").as_str()));
        assert_eq!(design_raw(&core), scene_json("a"));

        // A PULL cancels a pending TAKE and drops what it parked.
        core.cmd_promote(0.0, Quantize::Bar).unwrap();
        core.apply_design_scene(scene_json("a"), "scene", Actor::Ui, None);
        settle(&mut core);
        core.cmd_pull(Actor::Ui).unwrap();
        assert!(core.take.is_none());
        assert_eq!(design_raw(&core), scene_json("c"), "design is the wall again");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// §2.14: a GPU validation error never panics the render thread. A bad
    /// command in the live leg drops one frame; a design plan the GPU keeps
    /// refusing is rejected (its leg holds its last frame) while the wall plays
    /// on; a replacement plan draws again; a shader the device refuses is an
    /// error, never a cached pipeline.
    #[test]
    fn the_frame_guard_contains_gpu_errors() {
        let dir = std::env::temp_dir().join(format!("wzrd-frame-guard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // a red, b green (the offscreen output is BGRA: red reads at byte 2).
        for (name, colour) in [("a", [255, 0, 0, 255]), ("b", [0, 255, 0, 255])] {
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
        core.set_persist(false);
        if core.init_gpu_offscreen(64, 32, None).is_err() {
            eprintln!("no adapter — skipping");
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        core.gpu_guard().unwrap().set_strict(false);
        let errors = || crate::gpu_guard::json();
        let n = |v: &serde_json::Value, k: &str| v[k].as_u64().unwrap();
        let wall_red = |core: &Core| {
            let px = core.gpu.as_ref().unwrap().read_offscreen_output();
            let at = (16 * 64 + 32) * 4;
            let ok = px[at + 2] > 100 && px[at + 1] < 30;
            if !ok {
                eprintln!("wall pixel (BGRA) {:?}", &px[at..at + 4]);
            }
            ok
        };
        core.clip_fade.set_seconds(0.0);
        // Masters from a stray session.json must not dim what's read back.
        core.masters.set("brightness", 1.0).unwrap();
        core.masters.set("saturation", 1.0).unwrap();
        let t0 = Instant::now();
        while !wall_red(&core) {
            assert!(t0.elapsed() < Duration::from_secs(5), "the wall never played clip a");
            core.redraw().unwrap();
        }
        let before = errors();

        // One bad command in the live leg: that frame is dropped, nothing else.
        core.spike_gpu_validation(false);
        core.redraw().unwrap();
        let after = errors();
        assert_eq!(n(&after, "frames_dropped"), n(&before, "frames_dropped") + 1);
        assert!(n(&after, "gpu_validation") > n(&before, "gpu_validation"));
        assert!(core.gpu_isolate_frames > 0, "the next frames isolate");
        for _ in 0..3 {
            core.redraw().unwrap();
        }
        assert!(core.plan.as_ref().unwrap().gpu_rejected_at.is_none(), "a one-off error rejects no plan");
        assert!(wall_red(&core), "the wall is back");

        // A design plan the GPU keeps refusing: rejected, the wall plays on.
        core.set_preview_params(PreviewParams { source: Some(PreviewSource::Design), ..Default::default() });
        core.set_preview_visible(true);
        core.spike_gpu_validation(true);
        let dropped = n(&errors(), "frames_dropped");
        let (live0, _) = core.composites_rendered();
        let t0 = Instant::now();
        while core.design.as_ref().unwrap().plan.as_ref().unwrap().gpu_rejected_at.is_none() {
            assert!(t0.elapsed() < Duration::from_secs(5), "the design leg never drew");
            core.redraw().unwrap();
        }
        for _ in 0..5 {
            core.redraw().unwrap();
        }
        assert_eq!(n(&errors(), "frames_dropped"), dropped, "isolating: the design leg's part drops, not the frame");
        assert!(core.composites_rendered().0 > live0, "live keeps drawing");
        assert!(wall_red(&core), "the wall still plays");

        // A new draft replaces the rejected plan and draws.
        core.apply_design_scene(scene_json("b"), "scene", Actor::Ui, None);
        settle(&mut core);
        let errs = n(&errors(), "gpu_validation");
        let (_, design0) = core.composites_rendered();
        let t0 = Instant::now();
        while core.composites_rendered().1 == design0 {
            assert!(t0.elapsed() < Duration::from_secs(5), "the new design plan never drew");
            core.redraw().unwrap();
        }
        assert!(core.design.as_ref().unwrap().plan.as_ref().unwrap().gpu_rejected_at.is_none());
        assert_eq!(n(&errors(), "gpu_validation"), errs, "the replacement draws cleanly");

        // A shader that parses but the device refuses (a binding the pipeline
        // layout doesn't have) is an error, not a cached pipeline.
        let gpu = core.gpu.as_ref().unwrap();
        let bad = crate::gpu::EffectSource::new(
            "@group(0) @binding(99) var<uniform> stray: vec4<f32>;\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n  return stray * mask;\n}\n",
        );
        assert!(gpu.compile_user_pipeline("guard-test-bad", &bad).is_err(), "the device refuses it");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// §5.10 `effect.upsert` against an operator's draft (agent feedback 2026-11-20/21):
    /// a type error only naga's validator sees is refused with its line and nothing
    /// written; a descriptor that drops a dial a draft layer still passes is refused
    /// before disk, naming the layer and the dial; an effect no draft layer runs is
    /// saved without re-applying the draft, so another layer's failure can't become its
    /// error; and a used effect saved while another layer fails says so as a warning.
    #[test]
    fn an_upsert_refuses_what_would_break_and_never_borrows_another_layers_error() {
        let dir = std::env::temp_dir().join(format!("wzrd-upsert-fit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (pack, effects) = (dir.join("pack"), dir.join("effects"));
        std::fs::create_dir_all(&pack).unwrap();
        image::GrayImage::from_pixel(64, 32, image::Luma([255])).save(pack.join("a.png")).unwrap();
        std::fs::write(
            pack.join("pack.json"),
            r#"{"version":1,"projector_resolution":[64,32],"regions":[{"id":"a","mask":"a.png"}]}"#,
        )
        .unwrap();
        let body = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(f_param(0u) * mask); }";
        let dial = |name: &str| serde_json::json!({ "inputs": [{ "name": name, "type": "float", "default": 0.5 }] });
        for fx in ["dye", "glow"] {
            std::fs::create_dir_all(effects.join(fx)).unwrap();
            std::fs::write(effects.join(fx).join("shader.wgsl"), body).unwrap();
            std::fs::write(effects.join(fx).join("descriptor.json"), dial("detail").to_string()).unwrap();
        }
        let layer = |id: &str, fx: &str| serde_json::json!({ "id": id, "select": { "region": "a" }, "effect": fx, "params": { "detail": 0.2 } });
        let scene = dir.join("scene.json");
        let json = serde_json::json!({ "version": 1, "pack": "pack", "layers": [layer("a", "dye"), layer("b", "glow")] });
        std::fs::write(&scene, json.to_string()).unwrap();
        let cli = Cli {
            pack: None,
            scene,
            effects: Some(effects.clone()),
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
        let upsert = |core: &mut Core, name: &str, wgsl: &str, descriptor: Option<serde_json::Value>| {
            let (tx, rx) = crossbeam_channel::bounded(1);
            let cmd = rpc::Command::EffectUpsert { name: name.into(), wgsl: wgsl.into(), descriptor, actor: Actor::Agent, reply: tx };
            rpc::handle(core, EngineCommand::new(cmd));
            settle(core);
            rx.recv_timeout(Duration::from_secs(10)).expect("upsert replied")
        };

        // Parses, but `vec2 * vec4` is a type error: refused on its own line, nothing written.
        let typed = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    let p = uv * state.resolution / 2.0;\n    return vec4<f32>(p, 0.0, mask);\n}\n";
        let err = upsert(&mut core, "ember", typed, None).unwrap_err();
        assert!(err.contains("line 2:"), "{err}");
        assert!(!effects.join("ember").exists(), "a refused shader wrote its folder");

        // `detail` renamed while draft layer "a" passes it: refused before disk.
        let err = upsert(&mut core, "dye", body, Some(dial("simplify"))).unwrap_err();
        assert!(err.contains(r#"layer "a" passes "detail""#) && err.contains(r#""widget": "hidden""#), "{err}");
        assert_eq!(std::fs::read_to_string(effects.join("dye/descriptor.json")).unwrap(), dial("detail").to_string(), "disk untouched");

        // A hand edit leaves layer "a" failing on its own (the state the old upsert left behind).
        std::fs::write(effects.join("dye/descriptor.json"), dial("simplify").to_string()).unwrap();
        core.registry.rescan_disk();
        let rev = core.changes.rev();
        let saved = upsert(&mut core, "ember", body, None).expect("an unused effect saves");
        assert_eq!((saved["applied"].clone(), saved["note"].clone()), (serde_json::json!(false), serde_json::json!("saved to the library; no design layer uses it")));
        assert!(effects.join("ember/shader.wgsl").is_file());
        assert_eq!(core.changes.rev(), rev + 1, "one `effects` entry, no design apply");

        // "glow" is in the draft, but the draft can't re-apply: saved, the failure a warning.
        let saved = upsert(&mut core, "glow", &format!("{body}\n"), None).expect("saved despite layer a");
        let warning = saved["warnings"][0].as_str().unwrap_or_default();
        assert!(saved["applied"] == false && warning.contains(r#"layer "a""#), "{saved}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
