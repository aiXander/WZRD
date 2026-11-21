//! `render-core --still`: look at a scene without touching the wall.
//!
//! A one-shot windowless host beside `bench.rs`: its own process and device, so it
//! can't stall a running engine's render thread (it still shares the GPU, so callers
//! run one at a time). It renders the scene at the given moments, writes a JPEG per
//! moment plus `still.json`, and exits: 0 when it rendered, even with warnings,
//! non-zero on errors. Contract: `docs/reference/render-engine.md` §2.12.
//!
//! The order is the point:
//!
//! 1. **Pre-flight, no render device.** Every layer's effect, params and selector
//!    resolve, and every shader goes through naga with its errors mapped back to its
//!    own lines, then through a shadow device (`warm.rs`), which catches what naga
//!    doesn't (a binding the layout lacks). A bad shader reaching the render device
//!    would panic the process with no report.
//! 2. **Stills.** The speed master holds the clock at 0, so a moment stays put
//!    while its clips decode.
//! 3. **GPU cost.** The clock runs again and the preview blit is off, so the number
//!    is what the scene costs on a wall.
//!
//! A scene with a memory layer (an effect with `fn update`, shader-memory K11) can't
//! jump to a moment: its picture depends on every frame before. Step 2 then
//! simulates every frame from 0 at a fixed 1/60 s up to each moment, paced by its own
//! GPU time rather than the 60 fps cap, and `still.json` carries `warmup_frames` and
//! `memory_stats` (per-channel mean/max of each memory every 0.5 s, and a diagnosis:
//! `steady`, `grows`, `dies`, `blew up`; K14).

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use serde::Serialize;
use serde_json::Value;

use crate::bench::{free_udp_port, spawn_osc_pin, AudioPin};
use crate::core::{Core, EffectWarm, PreviewParams};
use crate::effects::{EffectKind, EffectRegistry, LayerEffect};
use crate::osc::AudioBand;
use crate::pack::LoadedPack;
use crate::scene::{resolve_selector, LayerSpec, SceneFile};
use crate::warm::Precompiler;
use crate::{Cli, PerfMode};

/// `render-core --still --scene piece.json --effects <dir> --at 0,2.5,5 --out <dir>`.
/// Parsed by `main.rs` when `--still` is present; the engine's `Cli` stays untouched.
#[derive(Parser, Debug, Clone)]
#[command(name = "render-core --still", about = "Render a scene's moments to stills, windowless")]
pub struct StillArgs {
    #[arg(long)]
    pub still: bool,
    /// A plain scene file.
    #[arg(long)]
    pub scene: PathBuf,
    /// The effects directory. Required: its default, `<scene dir>/effects`, doesn't
    /// exist in a piece's folder, so every library effect would fail while the
    /// built-in `videoClip` still worked.
    #[arg(long)]
    pub effects: PathBuf,
    /// Moments to render, comma-separated seconds of transport time.
    #[arg(long, value_delimiter = ',', required = true)]
    pub at: Vec<f64>,
    /// Where the stills and `still.json` go; created if missing.
    #[arg(long)]
    pub out: PathBuf,
    /// How much of the wall model to show: 0 = what the projector is sent, 1 = what
    /// the audience sees (the same physics as `--simulate`). Default: the Design
    /// room's, so a still looks like the operator's monitor.
    #[arg(long, default_value_t = 0.5)]
    pub surface: f32,
    /// The Wall correction master, 0..1. Default: the show's own (its `session.json`).
    #[arg(long)]
    pub wall_correction: Option<f32>,
    /// Render the canvas at this fraction of the pack's size (0 < s ≤ 1): a memory
    /// film at ½ resolution simulates in a second or two.
    #[arg(long, default_value_t = 1.0)]
    pub scale: f32,
    /// Width of each still in pixels (default: the canvas, capped at 1024). Pass the
    /// canvas width to get stills at full size, e.g. to bake a piece into a clip.
    #[arg(long)]
    pub width: Option<u32>,
    /// Skip the GPU-cost window after the stills (`gpu_ms` reads null).
    #[arg(long)]
    pub no_cost: bool,
    /// The fake audio the scene hears: `low,mid,high` levels, 0..1 each. A band above 0
    /// also gets onsets; `0,0,0` is silence. Default: every band at 1 (the worst case).
    #[arg(long, value_delimiter = ',')]
    pub audio: Option<Vec<f32>>,
}

/// Never faster: this may run beside a projector, and it shares that GPU.
const FRAME_CAP_HZ: u32 = 60;
/// Time every other frame in the cost window. A timed frame runs alone on the GPU.
const GPU_TIMING_EVERY: u32 = 2;
/// How long a moment's clips get to show their frame before it's a warning.
const CLIP_WAIT: Duration = Duration::from_secs(5);
/// Frames after a moment's clips are ready. `clips_ready` allows a frame shown a few
/// frames off the playhead, and the decoder needs a beat to land the exact one.
const SETTLE_FRAMES: usize = 4;
const SNAPSHOT_WAIT: Duration = Duration::from_secs(10);
/// Before the cost window: the GPU downclocks while the clock is held.
const COST_WARMUP_FRAMES: usize = 30;
const COST_FRAMES: usize = 90;
/// The layers-heavy bench pin and the probe's worst case: every band at 1, onsets
/// at 8 Hz. On for the stills too, so a reactive layer shows up rather than sitting
/// dark, and one run has one audio state.
const AUDIO_ONSET_HZ: f32 = 8.0;
const AUDIO_WAIT: Duration = Duration::from_secs(2);
const SHADOW_COMPILE_WAIT: Duration = Duration::from_secs(60);
/// K11: a memory scene simulates at this fixed step, from 0.
const SIM_STEP: f64 = 1.0 / 60.0;
/// …and may use at most this share of the GPU while it does, so a heavy memory effect's
/// film can't crowd a projector sharing the GPU (films looped back to back beside a paced
/// `layers-heavy` left its frame-interval p95 unchanged, even unthrottled; 12 % made a 10 s
/// film take ≈ 15 s, 50 % ≈ 3 s). Without timestamp queries: the 60 fps cap.
const SIM_GPU_SHARE: f64 = 0.5;
/// …sleeping in chunks of at least this, not a sliver per frame.
const SIM_MIN_SLEEP: Duration = Duration::from_millis(8);
/// `memory_stats` samples this often, simulated.
const STATS_EVERY_FRAMES: u64 = 30;
/// Past this much simulated time a still warns: it takes a while, even paced.
const SIM_WARN_SEC: f64 = 60.0;
/// `blew up`: the update's sanitizer clamped (or marked a NaN/Inf at) ±65 000.
const MEMORY_CLAMP: f32 = 65000.0;

/// `still.json`, the contract with whoever gates a scene on it.
#[derive(Serialize, Default)]
struct Report {
    ok: bool,
    stills: Vec<Still>,
    warnings: Vec<String>,
    errors: Vec<StillError>,
    /// Median of the cost window, ms. `null` when the adapter has no timestamp
    /// queries: unmeasured, not free.
    gpu_ms: Option<GpuMs>,
    layers: usize,
    clips: usize,
    /// The Wall correction the stills were drawn with (0..1).
    wall_correction: f32,
    /// Frames simulated from 0 to reach the moments (a memory scene); 0 otherwise.
    warmup_frames: u64,
    /// Per memory layer (or stage) id; empty without memory.
    memory_stats: std::collections::BTreeMap<String, MemoryStats>,
}

#[derive(Serialize)]
struct MemoryStats {
    /// The memory's rect, canvas uv: where to crop a still to see it.
    #[serde(rename = "box")]
    box_uv: [f32; 4],
    samples: Vec<MemorySample>,
    diagnosis: &'static str,
}

#[derive(Serialize, Clone)]
struct MemorySample {
    t: f64,
    mean: [f32; 4],
    max: [f32; 4],
}

#[derive(Serialize)]
struct Still {
    at: f64,
    path: PathBuf,
}

/// `layer` is null when the problem isn't one layer's. `line`/`col` are 1-based in
/// the shader's own source, null when the error isn't located there.
#[derive(Serialize, Debug, PartialEq)]
struct StillError {
    layer: Option<String>,
    line: Option<u32>,
    col: Option<u32>,
    message: String,
}

impl StillError {
    fn of_layer(layer: &str, message: String) -> Self {
        Self { layer: Some(layer.to_string()), line: None, col: None, message }
    }

    fn general(message: String) -> Self {
        Self { layer: None, line: None, col: None, message }
    }
}

#[derive(Serialize)]
struct GpuMs {
    total: f64,
    passes: serde_json::Map<String, Value>,
}

/// Runs and exits the process. `engine` is never dropped: `process::exit` skips engine
/// teardown on purpose, so a slow or stuck one can't hold up the report or the exit code.
pub fn run(args: StillArgs) -> ! {
    let mut report = Report::default();
    let mut engine = None;
    let code = match prepare_out(&args.out) {
        Ok(out) => {
            if let Err(e) = render(&args, &out, &mut report, &mut engine) {
                report.errors.push(StillError::general(format!("{e:#}")));
            }
            // §2.14: the engine survives GPU errors, so a still must not pass
            // over them — they used to panic the run.
            let gpu_errors = crate::gpu_guard::error_count();
            if gpu_errors > 0 {
                let last = crate::gpu_guard::last_message().unwrap_or_default();
                report.errors.push(StillError::general(format!("{gpu_errors} GPU error(s); last: {last}")));
            }
            report.ok = report.errors.is_empty();
            let written = serde_json::to_string_pretty(&report)
                .map_err(anyhow::Error::from)
                .and_then(|json| std::fs::write(out.join("still.json"), json).map_err(Into::into));
            match written {
                Ok(()) if report.ok => 0,
                Ok(()) => 1,
                Err(e) => {
                    log::error!("writing still.json: {e:#}");
                    1
                }
            }
        }
        Err(e) => {
            log::error!("--out: {e:#}");
            1
        }
    };
    std::process::exit(code)
}

/// The output dir, absolute, without an old report: a crash must not leave a
/// previous run's verdict behind.
fn prepare_out(out: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let out = out.canonicalize()?;
    match std::fs::remove_file(out.join("still.json")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e).context("clearing an old still.json"),
        _ => Ok(out),
    }
}

/// Fills `report`. Errors a layer owns land in `report.errors` with nothing rendered;
/// an `Err` is everything else. The engine lives in the caller's `engine`.
fn render(args: &StillArgs, out: &Path, report: &mut Report, engine: &mut Option<Core>) -> Result<()> {
    if !args.effects.is_dir() {
        bail!("--effects {} is not a directory", args.effects.display());
    }
    if let Some(bad) = args.at.iter().find(|t| !t.is_finite() || **t < 0.0) {
        bail!("--at takes seconds from 0 up, got {bad}");
    }
    if !(args.scale > 0.0 && args.scale <= 1.0) {
        bail!("--scale takes a fraction in (0, 1], got {}", args.scale);
    }
    let osc_addr = free_udp_port()?;
    let cli = Cli {
        pack: None,
        scene: args.scene.clone(),
        effects: Some(args.effects.clone()),
        display: None,
        windowed: false,
        no_osc: false,
        osc_addr,
        ws_addr: None,
        frame_cap_hz: FRAME_CAP_HZ,
        perf: PerfMode::On,
        gpu_timing: GPU_TIMING_EVERY,
    };
    let core = engine.insert(Core::with_topology(&cli, false)?);
    report.layers = core.scene().layers.len();

    report.errors = preflight(core.scene(), core.registry(), core.pack());
    if !report.errors.is_empty() {
        return Ok(());
    }

    core.set_effect_warm(EffectWarm::Off);
    let (width, height) = core.composite_size();
    let scaled = |v: u32| ((v as f32 * args.scale).round() as u32).max(1);
    let (width, height) = (scaled(width), scaled(height));
    core.init_gpu_offscreen(width, height, None)?;
    // A still shows the wall the scene reads: wait for the surface maps, then for the
    // layers' bakes on it (shader-memory P1; one too heavy for a show is refused, P2).
    core.finish_surface_loads();
    for why in core.finish_bakes() {
        report.warnings.push(format!("bake refused: {why}"));
    }
    core.attach_preview_offscreen(width, height)?;
    core.set_preview_params(PreviewParams { surface: Some(args.surface), ..Default::default() });
    core.set_preview_visible(true);

    let plan = core.live_plan().ok_or_else(|| anyhow!("the scene's plan failed to build (see the log)"))?;
    report.warnings.extend(plan.warnings.iter().cloned());
    report.clips = plan.clip_count();

    let (ctx, _) = core.control_channel();
    // A session.json in the scene's folder mustn't dim or stop what this shows.
    for (master, value) in [("brightness", 1.0), ("saturation", 1.0), ("audioListen", 1.0), ("speed", 0.0)] {
        ctx.masters.set(master, value)?;
    }
    if let Some(strength) = args.wall_correction {
        ctx.wall_correction.set(strength);
    }
    report.wall_correction = ctx.wall_correction.get();
    let lmh = match args.audio.as_deref() {
        None => [1.0; 3],
        Some(&[l, m, h]) => [l, m, h].map(|v| v.clamp(0.0, 1.0)),
        Some(other) => anyhow::bail!("--audio takes three levels (low,mid,high), got {}", other.len()),
    };
    let pin = AudioPin { lmh, onset_hz: AUDIO_ONSET_HZ };
    let _osc = spawn_osc_pin(osc_addr, pin, Arc::new(AtomicBool::new(false)))?;
    wait_for_audio(core, lmh);

    let memory = !core.read_memories().is_empty();
    // Slots (K12) accumulate like a memory: simulated from 0 too (K11).
    if memory || core.keeps_slots() {
        core.set_memory_diagnosis(memory);
        simulate(core, args, out, report)?;
    } else {
        for (i, &at) in args.at.iter().enumerate() {
            // The jump reads as a huge playhead step, which widens what counts
            // as "current" for the one frame that sees it: a verdict needs two.
            core.seek_transport(at);
            settle(core, at, 2, report)?;
            report.stills.push(write_still(core, out, i, at, args.width)?);
        }
    }

    if args.no_cost {
        return Ok(());
    }
    ctx.masters.set("speed", 1.0)?;
    core.set_preview_visible(false);
    report.gpu_ms = measure_gpu(core)?;
    Ok(())
}

/// K11: a memory scene's moments, simulated. Every frame from 0 at [`SIM_STEP`] up to
/// each moment (in time order; the stills keep the order they were asked in), the
/// speed master still holding the clock between steps, so a frame's `dt` is exactly
/// the step and the settle frames before a snapshot (`dt` 0) run no update. Paced by
/// the GPU time the frames took ([`SimPacer`]).
fn simulate(core: &mut Core, args: &StillArgs, out: &Path, report: &mut Report) -> Result<()> {
    let mut order: Vec<(usize, f64)> = args.at.iter().copied().enumerate().collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1));
    let last = order.last().map_or(0.0, |o| o.1);
    if last > SIM_WARN_SEC {
        report.warnings.push(format!(
            "a memory scene simulates every frame from 0: {last} s is {} frames",
            (last / SIM_STEP).ceil()
        ));
    }
    let mut samples: std::collections::BTreeMap<String, ([f32; 4], Vec<MemorySample>)> = Default::default();
    let mut sample = |core: &Core, t: f64| {
        for (layer, box_uv, mean, max) in core.read_memories() {
            let entry = samples.entry(layer).or_insert_with(|| (box_uv, Vec::new()));
            entry.0 = box_uv;
            entry.1.push(MemorySample { t: (t * 1000.0).round() / 1000.0, mean, max });
        }
    };
    let mut frames: u64 = 0;
    let mut off_frame = 0u64;
    let mut pacer = SimPacer::new();
    core.seek_transport(0.0);
    pacer.frame(core)?;
    let mut stills: Vec<Option<Still>> = (0..order.len()).map(|_| None).collect();
    for (i, at) in order {
        while (frames as f64) * SIM_STEP < at - 1e-9 {
            frames += 1;
            let t = (frames as f64 * SIM_STEP).min(at);
            core.seek_transport(t);
            pacer.frame(core)?;
            if !core.live_plan().is_some_and(|p| p.clips_ready()) {
                off_frame += 1;
            }
            if frames % STATS_EVERY_FRAMES == 0 {
                sample(core, t);
            }
        }
        // The clock doesn't move while it settles, so no update runs (dt 0).
        settle(core, at, 1, report)?;
        stills[i] = Some(write_still(core, out, i, at, args.width)?);
    }
    if frames % STATS_EVERY_FRAMES != 0 {
        sample(core, last);
    }
    if off_frame > 0 {
        report.warnings.push(format!(
            "{off_frame} of {frames} simulated frames drew a clip a frame or more off its playhead (memory saw it unbound there)"
        ));
    }
    report.stills = stills.into_iter().flatten().collect();
    report.warmup_frames = frames;
    report.memory_stats = samples
        .into_iter()
        .map(|(layer, (box_uv, samples))| {
            let diagnosis = diagnose(&samples);
            (layer, MemoryStats { box_uv, samples, diagnosis })
        })
        .collect();
    Ok(())
}

/// Paces a simulation to [`SIM_GPU_SHARE`] on the running totals: it sleeps only once the
/// GPU time spent is ahead of the share of the wall time since the start, so a sleep that
/// oversleeps counts against the budget (600 small sleeps overshot by ≈ 4 ms each), and
/// the work comes in bursts that keep the GPU clocked up (paced per frame at 12 %, an idle
/// Apple GPU clocked down and each frame read 2.5× its cost, which grew the sleeps).
struct SimPacer {
    started: Instant,
    gpu_s: f64,
}

impl SimPacer {
    fn new() -> Self {
        Self { started: Instant::now(), gpu_s: 0.0 }
    }

    /// One simulated frame: no 60 fps cap while timestamps read back (the cap stands in
    /// until they do, and for good without them).
    fn frame(&mut self, core: &mut Core) -> Result<()> {
        let timed = core.perf_mut().gpu_total_latest_ms().is_some();
        step(core, !timed)?;
        // The latest reading lags a few frames and repeats between readbacks: an estimate
        // of this frame's cost, which is all the pacing needs.
        if let Some(gpu_ms) = core.perf_mut().gpu_total_latest_ms() {
            self.gpu_s += f64::from(gpu_ms) / 1000.0;
            let due = Duration::from_secs_f64(self.gpu_s / SIM_GPU_SHARE);
            if let Some(ahead) = due.checked_sub(self.started.elapsed()) {
                if ahead >= SIM_MIN_SLEEP {
                    std::thread::sleep(ahead);
                }
            }
        }
        Ok(())
    }
}

/// Render until the composite shows the moment the clock is at (`at`): its clips on
/// their frames and their `clip.energy` curves scanned, judged from the
/// `min_frames`-th frame on, then [`SETTLE_FRAMES`] more. A clip still off its
/// frame after [`CLIP_WAIT`] is a warning, not an error.
fn settle(core: &mut Core, at: f64, min_frames: usize, report: &mut Report) -> Result<()> {
    let started = Instant::now();
    let mut frames = 0;
    loop {
        frame(core)?;
        frames += 1;
        let plan = core.live_plan().ok_or_else(|| anyhow!("no plan"))?;
        let (clips, energy) = (plan.clips_ready(), plan.clip_energy_ready());
        if frames >= min_frames && clips && energy {
            break;
        }
        if started.elapsed() > CLIP_WAIT {
            if !clips {
                report.warnings.push(format!("at {at} s: a clip hasn't shown its frame after {CLIP_WAIT:?}"));
            }
            break;
        }
    }
    for _ in 0..SETTLE_FRAMES {
        frame(core)?;
    }
    Ok(())
}

/// The preview as `still_<i>.jpg` in `out`.
fn write_still(core: &mut Core, out: &Path, i: usize, at: f64, width: Option<u32>) -> Result<Still> {
    let path = out.join(format!("still_{i:02}.jpg"));
    std::fs::write(&path, snapshot(core, width)?).with_context(|| format!("writing {}", path.display()))?;
    Ok(Still { at, path })
}

/// K14's verdict on one memory over the simulated time: `blew up` when the update's
/// sanitizer fired (a value at the ±65 000 clamp, or a NaN/Inf, which the diagnosis
/// marks there); `dies` when it is all 0 at the end; `grows` when its mean is still
/// rising at the end (the last 2 s above every earlier 2 s window by 10 %, on any
/// channel); else `steady`.
fn diagnose(samples: &[MemorySample]) -> &'static str {
    if samples.iter().any(|s| s.max.iter().any(|&v| v >= MEMORY_CLAMP * 0.99)) {
        return "blew up";
    }
    let Some(last) = samples.last() else { return "dies" };
    if last.max.iter().all(|&v| v < 1e-4) {
        return "dies";
    }
    // Samples are 0.5 s apart: four of them span 2 s. Still rising = the last 2 s
    // beat every earlier 2 s window (from 1 s in) by 10 %: a clip's brightness
    // wobbling under a steady memory never does, a runaway always does.
    if samples.len() >= 8 {
        let n = samples.len();
        let mean = |range: &[MemorySample], c: usize| range.iter().map(|s| s.mean[c] as f64).sum::<f64>() / range.len() as f64;
        let rising = (0..4).any(|c| {
            let last = mean(&samples[n - 4..], c);
            let before = (2..=n - 8).map(|k| mean(&samples[k..k + 4], c)).fold(f64::MIN, f64::max);
            last > before.max(mean(&samples[n - 8..n - 4], c)) * 1.1 + 1e-3
        });
        if rising {
            return "grows";
        }
    }
    "steady"
}

/// Every layer, stage and master effect resolves, and every shader compiles. Collects them all, so
/// one reply can name every broken layer.
fn preflight(scene: &SceneFile, registry: &EffectRegistry, pack: &LoadedPack) -> Vec<StillError> {
    let mut errors = Vec::new();
    let mut shaders: Vec<(String, String, std::sync::Arc<crate::gpu::EffectSource>)> = Vec::new(); // (layer, pipeline key, wgsl)
    for layer in &scene.layers {
        if let Err(e) = resolve_selector(&layer.select, pack) {
            errors.push(StillError::of_layer(&layer.id, format!("{e:#}")));
        }
        let stages = layer.stages.iter().map(|s| layer.stage_as_layer(s));
        for entry in stages.chain(std::iter::once(layer.clone())) {
            check_effect(&entry, registry, &mut errors, &mut shaders);
        }
    }
    for post in &scene.post {
        check_effect(&crate::scene::post_as_layer(post), registry, &mut errors, &mut shaders);
    }
    if errors.is_empty() {
        errors = shadow_compile(&shaders);
    }
    errors
}

fn check_effect(
    layer: &LayerSpec,
    registry: &EffectRegistry,
    errors: &mut Vec<StillError>,
    shaders: &mut Vec<(String, String, std::sync::Arc<crate::gpu::EffectSource>)>,
) {
    let def = match crate::compositor::resolve_effect_def(layer, registry) {
        Ok(def) => def,
        Err(e) => return errors.push(StillError::of_layer(&layer.id, format!("{e:#}"))),
    };
    if let EffectKind::User { pipeline_key, wgsl, .. } = &def.kind {
        let found = shader_errors(&layer.id, wgsl);
        if found.is_empty() {
            shaders.push((layer.id.clone(), pipeline_key.clone(), wgsl.clone()));
        }
        errors.extend(found);
    }
    if let Err(e) = LayerEffect::from_params(def, &layer.params) {
        errors.push(StillError::of_layer(&layer.id, format!("{e:#}")));
    }
}

/// naga's verdict on one effect body, located in the body's own lines.
fn shader_errors(layer: &str, body: &str) -> Vec<StillError> {
    let composed = crate::gpu::compose_shader(body);
    let (message, spans) = match naga::front::wgsl::parse_str(&composed) {
        Err(e) => {
            let labels: Vec<_> = e.labels().map(|(span, text)| (span, text.to_owned())).collect();
            let detail = labels.first().map(|(_, t)| t.as_str()).filter(|t| !t.is_empty());
            let message = match detail {
                Some(t) if !e.message().contains(t) => format!("{}: {t}", e.message()),
                _ => e.message().to_string(),
            };
            (message, labels.into_iter().map(|(span, _)| span).collect::<Vec<_>>())
        }
        Ok(module) => {
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            );
            match validator.validate(&module) {
                Ok(_) => return Vec::new(),
                Err(e) => {
                    let spans = e.spans().map(|(span, _)| *span).collect();
                    (error_chain(&e), spans)
                }
            }
        }
    };
    // The narrowest span in the body: validation errors also carry the whole function.
    use crate::gpu::LineOrigin;
    let origins: Vec<(usize, LineOrigin, u32)> = spans
        .iter()
        .filter(|span| span.is_defined())
        .filter_map(|span| {
            let at = span.location(&composed);
            Some((span.to_range()?.len(), crate::gpu::line_origin(body, at.line_number), at.line_position))
        })
        .collect();
    let in_body = origins
        .iter()
        .filter_map(|&(len, origin, col)| match origin {
            LineOrigin::Body(line) => Some((len, line, col)),
            _ => None,
        })
        .min();
    let in_module = origins.iter().map(|o| o.1).find(|o| matches!(o, LineOrigin::Module(..)));
    let message = match (in_body, in_module) {
        (Some((_, line, _)), _) => crate::gpu::explain_error(body, LineOrigin::Body(line), &message),
        (None, Some(module)) => crate::gpu::explain_error(body, module, &message),
        (None, None) => format!("{message} (in the engine's wrapper around the shader: check `fn effect`'s signature)"),
    };
    let (line, col) = in_body.map(|(_, line, col)| (line, col)).unzip();
    vec![StillError { layer: Some(layer.to_string()), line, col, message }]
}

/// naga's validation errors say what's wrong only down their `source` chain.
fn error_chain(e: &dyn std::error::Error) -> String {
    let mut message = e.to_string();
    let mut cause = e.source();
    while let Some(c) = cause {
        message.push_str(": ");
        message.push_str(&c.to_string());
        cause = c.source();
    }
    message
}

/// Compile on a shadow device: an error scope there turns what the driver or layout
/// refuses into a message, where the render device would panic.
fn shadow_compile(shaders: &[(String, String, std::sync::Arc<crate::gpu::EffectSource>)]) -> Vec<StillError> {
    let compiler = Precompiler::spawn();
    let mut waiting: Vec<&String> = Vec::new();
    for (_, key, wgsl) in shaders {
        if !waiting.contains(&key) {
            waiting.push(key);
            compiler.submit(key, wgsl);
        }
    }
    let mut errors = Vec::new();
    let deadline = Instant::now() + SHADOW_COMPILE_WAIT;
    while !waiting.is_empty() {
        if Instant::now() > deadline {
            errors.push(StillError::general("shader compile timed out".into()));
            break;
        }
        for done in compiler.poll() {
            waiting.retain(|k| **k != done.key);
            if let Some(message) = done.error {
                for (layer, ..) in shaders.iter().filter(|(_, key, _)| *key == done.key) {
                    errors.push(StillError::of_layer(layer, message.clone()));
                }
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    errors
}

/// The pin's first packet. No audio is not the scene's fault, so this only logs.
fn wait_for_audio(core: &Core, lmh: [f32; 3]) {
    let deadline = Instant::now() + AUDIO_WAIT;
    let heard = |core: &Core| {
        [AudioBand::Low, AudioBand::Mid, AudioBand::High].iter().zip(lmh).all(|(b, want)| (core.audio_state().band(*b) - want).abs() < 0.01)
    };
    while !heard(core) {
        if Instant::now() > deadline {
            log::warn!("no audio pin after {AUDIO_WAIT:?}: audio.* reads 0 in this run");
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// One frame under the 60 fps cap.
fn frame(core: &mut Core) -> Result<()> {
    step(core, true)
}

/// One frame, `paced` by the frame cap or not.
fn step(core: &mut Core, paced: bool) -> Result<()> {
    core.poll_inbound();
    if core.exit_requested() {
        bail!("interrupted");
    }
    if paced {
        core.pace_frame();
    }
    core.redraw().map_err(|e| anyhow!("frame: {e:?}"))
}

/// What the preview shows now, as a JPEG. Its readback lands over later frames.
fn snapshot(core: &mut Core, width: Option<u32>) -> Result<Vec<u8>> {
    use base64::Engine;
    let (tx, rx) = crossbeam_channel::bounded(1);
    core.cmd_preview_snapshot(width, tx);
    let deadline = Instant::now() + SNAPSHOT_WAIT;
    let reply = loop {
        if let Ok(reply) = rx.try_recv() {
            break reply;
        }
        if Instant::now() > deadline {
            bail!("no snapshot after {SNAPSHOT_WAIT:?}");
        }
        frame(core)?;
    };
    let reply = reply.map_err(|e| anyhow!(e))?;
    let data = reply["data_b64"].as_str().ok_or_else(|| anyhow!("snapshot reply without data"))?;
    Ok(base64::engine::general_purpose::STANDARD.decode(data)?)
}

/// Median per pass, not p95: on the wall Mac the engine's own frames interleave with
/// these on the one GPU and land in some spans, which a p95 would charge to the scene.
fn measure_gpu(core: &mut Core) -> Result<Option<GpuMs>> {
    for _ in 0..COST_WARMUP_FRAMES {
        frame(core)?;
    }
    core.perf_mut().bench_begin(COST_FRAMES);
    for _ in 0..COST_FRAMES {
        frame(core)?;
    }
    let perf = core.perf_mut().bench_report();
    // The report's values are f32s: rounded, or JSON shows 0.5630000233650208.
    let ms = |v: f64| (v * 1000.0).round() / 1000.0;
    let Some(total) = perf.pointer("/gpu/total/p50").and_then(Value::as_f64) else {
        return Ok(None);
    };
    let mut passes = serde_json::Map::new();
    if let Some(all) = perf.pointer("/gpu/passes").and_then(Value::as_object) {
        for (name, pass) in all {
            if let Some(p50) = pass.get("p50").and_then(Value::as_f64) {
                passes.insert(name.clone(), ms(p50).into());
            }
        }
    }
    Ok(Some(GpuMs { total: ms(total), passes }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The contract is "line and col in the shader's own source", for both ways naga
    /// refuses a shader: a parse error, and a type error only the validator sees.
    #[test]
    fn shader_errors_land_on_the_bodys_own_lines() {
        let parse = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    let a = 1.0\n    return vec4<f32>(a);\n}\n";
        let found = &shader_errors("eyes", parse)[0];
        assert_eq!(found.layer.as_deref(), Some("eyes"));
        assert_eq!(found.line, Some(3), "{found:?}"); // naga trips on the `return` after the missing `;`
        assert!(found.col.is_some() && !found.message.is_empty(), "{found:?}");

        let invalid = "fn helper() -> f32 {\n    return vec2<f32>(1.0);\n}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    return vec4<f32>(helper());\n}\n";
        let found = &shader_errors("eyes", invalid)[0];
        assert_eq!(found.line, Some(2), "{found:?}");
        assert!(found.message.to_lowercase().contains("return"), "{found:?}");

        assert!(shader_errors("eyes", "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }\n").is_empty());
    }

    /// An error in the engine's wrapper has no line in the shader: saying line 1 would
    /// send an agent hunting in the wrong place.
    #[test]
    fn an_error_outside_the_body_has_no_line() {
        let found = &shader_errors("eyes", "fn not_effect() -> f32 { return 1.0; }\n")[0];
        assert_eq!((found.line, found.col), (None, None), "{found:?}");
        assert!(!found.message.is_empty());
    }
}
