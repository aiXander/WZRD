//! §5.6 shader pre-flight probe — a load *predictor* for pipelines entering
//! the design leg.
//!
//! The design leg shares the process and GPU with the live leg, so a
//! pathological AI-written shader entering *design* still stalls the *live*
//! output. Before a new pipeline is allowed into the design plan (whatever
//! the entry path — `effect.upsert`, watcher reloads, `scene.load`), the
//! engine renders it ~60 frames to a scratch offscreen target at **half**
//! pack resolution, measures p95 frame time, and scales it up to a predicted
//! full-res p95 (fragment cost scales with pixel count).
//!
//! **Two clocks.** Where the device has `TIMESTAMP_QUERY` a probe frame is
//! timed on the GPU: begin/end timestamps around its passes, in the session's
//! own query sets, read back with `map_async` on later loop iterations, so the
//! render thread never waits on the GPU and the live frame's work never lands
//! in a sample (perf-monitor §5, 2026-11-08). Without timestamps it is timed on
//! the wall clock: drain, submit, wait — at most the frames that fit the step
//! budget, after the live frame was presented. Every wait is bounded
//! ([`WAIT_TIMEOUT`]): a frame that doesn't finish in time is a red verdict,
//! never a frozen wall.
//!
//! Amendments baked in (2026-07-12 design review):
//!
//! - **Overhead calibration.** At reduced res a probe frame carries a fixed
//!   per-frame cost (wall clock: encode, submit, scheduling; GPU: the pass's
//!   clear and store); naively multiplying that by the pixel ratio predicts red
//!   for shaders that are fine. The first session probes a trivial shader to
//!   measure the fixed floor, then
//!   `predicted = overhead + (measured − overhead) × full_px/probe_px`.
//!   Half res (4× ratio) keeps the correction small — quarter res was
//!   rejected because a 16× ratio amplifies calibration error.
//! - **Pessimistic driver values.** A shader whose cost scales with an
//!   audio-driven param probes cheap in silence and blows the budget on the
//!   first drop. Probe uniforms pin `audio.*` to 1.0 and take continuous
//!   dials at their descriptor `max` where one exists (current value
//!   otherwise); a mode dial (`ui.options`) sits at its default, because its
//!   last option is arbitrary, not the worst ([`pinned_dial`]) — the probe
//!   answers "worst case at this venue", not "cost right now".
//!
//! Two more for the wall clock (2026-10-25, after the probe refused cheap
//! library effects at random — `kaleido` measured *below* the empty
//! calibration shader while `waveWarp` read red):
//!
//! - **Drain before timing.** The live leg's frame is usually still on the
//!   GPU queue when a probe frame is submitted; without a drain, its cost
//!   lands in the probe sample and is then multiplied by the pixel ratio.
//! - **Batched draws.** A cheap shader's real cost at half res is a few µs,
//!   far below the ~1 ms granularity of submit → wait wall time. Warmup
//!   doubles the draws per measured frame (up to `MAX_DRAWS`) while a frame
//!   stays under `BATCH_TARGET`, and finalize divides by that count, so
//!   timer noise shrinks by the same factor. GPU timestamps resolve µs, so
//!   that path always draws once.
//!
//! Verdict: each shader is judged alone, never against what else is running.
//! Three thresholds A < B < limit (predicted full-res p95, ms) give the cost
//! cue the operator reads: green (< A), yellow (A..B), orange (B..=limit), all
//! allowed in; whether a heavy one fits tonight is the operator's call, against
//! the live fps. Red (> limit) can't hold half the output's refresh even alone
//! (30 fps at 60 Hz) and is refused entry, the only hard gate. Thresholds are
//! venue state: they live in the §5.3 session sidecar, not scene.json, set via
//! `probe.setThresholds`; the limit tracks the output's frame budget until the
//! operator sets one.
//!
//! Probe frames are **sequenced between live frames** (`ProbeSession::step`
//! runs per render-loop iteration), so a probe burst costs the live output a
//! bounded slice per frame, never a stall. A shader heavy enough to cost a
//! frame on its own gets a short run ([`HEAVY_SAMPLES`]). Known residual risk:
//! an in-process probe cannot contain a shader that *hangs* the GPU device —
//! the wait cap only keeps the render thread from waiting on it; recovery is
//! the §5.11 contract's job.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::drivers::{DriverSpec, ScalarValue, SliderBank};
use crate::gpu::{FrameStateGpu, GpuContext, LayerParamsGpu, COMPOSITE_FORMAT};
use crate::gpu_timing::{MapFlag, Mapped};

/// Pipeline-cache key of the trivial calibration shader. Never evicted by
/// the §5.6 pipeline GC (it's in the retain set alongside the built-ins).
pub const PROBE_NULL_KEY: &str = "__wzrd_probe_null";

/// The calibration effect body — deliberately near-zero fragment cost so a
/// probe run of it measures the fixed per-frame floor.
pub const PROBE_NULL_WGSL: &str =
    "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(0.0); }";

/// [`PROBE_NULL_WGSL`] with its one parse, shared by the shadow and real compiles.
pub fn probe_null_source() -> std::sync::Arc<crate::gpu::EffectSource> {
    static SOURCE: std::sync::LazyLock<std::sync::Arc<crate::gpu::EffectSource>> =
        std::sync::LazyLock::new(|| crate::gpu::EffectSource::new(PROBE_NULL_WGSL));
    SOURCE.clone()
}

/// Frames rendered per probed pipeline / per calibration run. The first
/// `PROBE_WARMUP` are discarded (pipeline warmup, first-use residency).
const PROBE_FRAMES: u32 = 60;
const PROBE_WARMUP: u32 = 8;
const CALIBRATION_FRAMES: u32 = 40;

/// A shader whose single draw costs more than this above the floor at half
/// resolution (≈ 4× that, a whole 60 Hz frame, at full resolution) is heavy
/// whatever the thresholds: it is judged on `HEAVY_SAMPLES` frames after
/// `HEAVY_WARMUP`, so a heavy probe costs the wall about ten frames, not sixty.
const HEAVY_FRAME_MS: f32 = 4.0;
const HEAVY_WARMUP: u32 = 2;
const HEAVY_SAMPLES: u32 = 8;

/// Draw batching (wall clock only, see the module doc): warmup doubles a
/// probed item's draws per frame while a frame's wall time stays under
/// `BATCH_TARGET`. Calibration always draws once — it measures the floor.
const MAX_DRAWS: u32 = 32;
const BATCH_TARGET: Duration = Duration::from_micros(2000);

/// Per-iteration probe budget: with timestamps, the GPU ms of probe frames in
/// flight at once (one frame of unknown cost always may go); on the wall clock,
/// a frame starts only if the step's time so far plus the last frame's cost fits.
pub const STEP_BUDGET: Duration = Duration::from_micros(3500);
/// The same for the background warm-up (`Core::step_warm`), which only tests
/// while the projector output isn't on screen, so it can take more of a frame
/// and finish sooner. The preview keeps its frames.
pub const WARM_STEP_BUDGET: Duration = Duration::from_micros(8000);

/// Iterations in a row the host may hold a probe slice back for want of slack
/// (`Core::probe_has_slack`) before it runs one anyway, so a probe that never
/// fits still finishes — at most one frame in this many pays for it.
pub const MAX_PROBE_SKIPS: u8 = 3;

/// The longest the render thread waits on the GPU for a probe frame, a bake
/// tile or a readback (robustness audit #4). Past it the frame is a red
/// verdict ("one frame > 250 ms") and the probe stops feeding the GPU until
/// it drains: the wall keeps whatever the GPU still gives it instead of
/// freezing on an agent's runaway loop.
pub const WAIT_TIMEOUT: Duration = Duration::from_millis(250);

/// Wait for the GPU's submitted work, at most [`WAIT_TIMEOUT`]. False on a
/// timeout (or a lost device): the caller treats the work as unfinished.
pub(crate) fn wait_bounded(device: &wgpu::Device) -> bool {
    device
        .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(WAIT_TIMEOUT) })
        .is_ok_and(|s| s.wait_finished())
}

/// True once the GPU has finished `marker` (a zero-length wait: never blocks).
fn passed(device: &wgpu::Device, marker: wgpu::SubmissionIndex) -> bool {
    device
        .poll(wgpu::PollType::Wait { submission_index: Some(marker), timeout: Some(Duration::ZERO) })
        .is_ok_and(|s| s.wait_finished())
}

// ---------- thresholds ----------

/// The output's frame budget the engine assumes until the host reports the
/// display's refresh (`Core::set_output_refresh_hz`).
const DEFAULT_FRAME_BUDGET_MS: f32 = (1000.0 / crate::perf::BUDGET_HZ) as f32;
/// Red = a predicted frame longer than this many output frames (2 = can't hold
/// half the refresh, 30 fps at 60 Hz) while no operator limit is set.
const LIMIT_FRAMES: f32 = 2.0;

/// Operator thresholds A < B < limit (ms of predicted full-res p95). Atomics so the
/// WS thread writes inline (`probe.setThresholds`) and the render thread
/// reads lock-free, mirroring the §5.4 `Masters` pattern.
pub struct ProbeThresholds {
    a_ms: AtomicU32,
    b_ms: AtomicU32,
    /// The operator's limit; 0 = automatic ([`LIMIT_FRAMES`] × the frame budget).
    limit_ms: AtomicU32,
    frame_budget_ms: AtomicU32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProbeThresholdsSnapshot {
    pub a_ms: f32,
    pub b_ms: f32,
    /// The refuse limit in effect.
    pub limit_ms: f32,
    /// True while the limit follows the output's frame budget (no operator limit).
    #[serde(default)]
    pub limit_auto: bool,
}

impl Default for ProbeThresholdsSnapshot {
    fn default() -> Self {
        // GPU ms (timestamps), re-derived on the M2 so every bundled example and
        // library effect keeps the band it had under the wall-clock 3 / 8 ms
        // (render-engine.md §2.6): bloom/drift/vbars 0.1–0.2 ms (green),
        // contours/flow_noise/silk 1.2–2.5 ms (yellow).
        Self { a_ms: DEFAULT_A_MS, b_ms: DEFAULT_B_MS, limit_ms: LIMIT_FRAMES * DEFAULT_FRAME_BUDGET_MS, limit_auto: true }
    }
}

const DEFAULT_A_MS: f32 = 1.2;
const DEFAULT_B_MS: f32 = 4.0;

impl ProbeThresholds {
    pub fn new() -> Arc<Self> {
        let d = ProbeThresholdsSnapshot::default();
        Arc::new(Self {
            a_ms: AtomicU32::new(d.a_ms.to_bits()),
            b_ms: AtomicU32::new(d.b_ms.to_bits()),
            limit_ms: AtomicU32::new(0.0f32.to_bits()),
            frame_budget_ms: AtomicU32::new(DEFAULT_FRAME_BUDGET_MS.to_bits()),
        })
    }

    /// Validate + store. Fails loudly on non-finite / non-positive / out of order.
    /// A `limit_ms` equal to the automatic limit keeps it automatic (the Debug
    /// panel sends back the limit it was shown).
    pub fn set(&self, a_ms: f32, b_ms: f32, limit_ms: f32) -> Result<()> {
        let keep_auto = self.limit_auto() && (limit_ms - self.auto_limit_ms()).abs() < 0.05;
        self.store(a_ms, b_ms, (!keep_auto).then_some(limit_ms))
    }

    /// A and B; the limit stays as it is (automatic or the operator's).
    pub fn set_bands(&self, a_ms: f32, b_ms: f32) -> Result<()> {
        let explicit = f32::from_bits(self.limit_ms.load(Ordering::Relaxed));
        self.store(a_ms, b_ms, (explicit > 0.0).then_some(explicit))
    }

    /// `limit_ms: None` = automatic.
    fn store(&self, a_ms: f32, b_ms: f32, limit_ms: Option<f32>) -> Result<()> {
        let limit = limit_ms.unwrap_or_else(|| self.auto_limit_ms());
        if !a_ms.is_finite() || !b_ms.is_finite() || !limit.is_finite() {
            bail!("thresholds must be finite");
        }
        if a_ms <= 0.0 || b_ms <= 0.0 || limit > 1000.0 {
            bail!("thresholds must be in (0, 1000] ms");
        }
        if a_ms >= b_ms {
            bail!("threshold A ({a_ms} ms) must be below B ({b_ms} ms)");
        }
        if b_ms >= limit {
            bail!("threshold B ({b_ms} ms) must be below the limit ({limit} ms)");
        }
        self.a_ms.store(a_ms.to_bits(), Ordering::Relaxed);
        self.b_ms.store(b_ms.to_bits(), Ordering::Relaxed);
        self.limit_ms.store(limit_ms.unwrap_or(0.0).to_bits(), Ordering::Relaxed);
        Ok(())
    }

    /// The output's frame period (the host knows the display's refresh). The
    /// automatic limit follows it; an operator limit doesn't.
    pub fn set_frame_budget_ms(&self, ms: f32) {
        if ms.is_finite() && (1.0..=100.0).contains(&ms) {
            self.frame_budget_ms.store(ms.to_bits(), Ordering::Relaxed);
        }
    }

    pub fn frame_budget_ms(&self) -> f32 {
        f32::from_bits(self.frame_budget_ms.load(Ordering::Relaxed))
    }

    fn auto_limit_ms(&self) -> f32 {
        LIMIT_FRAMES * self.frame_budget_ms()
    }

    fn limit_auto(&self) -> bool {
        f32::from_bits(self.limit_ms.load(Ordering::Relaxed)) <= 0.0
    }

    pub fn a_ms(&self) -> f32 {
        f32::from_bits(self.a_ms.load(Ordering::Relaxed))
    }
    pub fn b_ms(&self) -> f32 {
        f32::from_bits(self.b_ms.load(Ordering::Relaxed))
    }

    pub fn limit_ms(&self) -> f32 {
        let explicit = f32::from_bits(self.limit_ms.load(Ordering::Relaxed));
        // B can sit above a shrunken automatic limit (a faster display): the
        // limit never drops under B, so the bands stay ordered.
        if explicit > 0.0 {
            explicit
        } else {
            self.auto_limit_ms().max(self.b_ms())
        }
    }

    pub fn snapshot(&self) -> ProbeThresholdsSnapshot {
        ProbeThresholdsSnapshot {
            a_ms: self.a_ms(),
            b_ms: self.b_ms(),
            limit_ms: self.limit_ms(),
            limit_auto: self.limit_auto(),
        }
    }

    pub fn band(&self, predicted_ms: f32) -> Band {
        Band::classify(predicted_ms, self.a_ms(), self.b_ms(), self.limit_ms())
    }

    /// Restore from the session sidecar (validated through `store`; a
    /// hand-edited file can't smuggle a wrong order in).
    pub fn restore(&self, snap: &ProbeThresholdsSnapshot) {
        let limit = (!snap.limit_auto).then_some(snap.limit_ms);
        if let Err(e) = self.store(snap.a_ms, snap.b_ms, limit) {
            log::warn!("ignoring probe thresholds from session sidecar: {e}");
        }
    }
}

// ---------- verdict ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Band {
    Green,
    Yellow,
    Orange,
    Red,
}

impl Band {
    pub fn as_str(&self) -> &'static str {
        match self {
            Band::Green => "green",
            Band::Yellow => "yellow",
            Band::Orange => "orange",
            Band::Red => "red",
        }
    }

    pub(crate) fn classify(predicted_ms: f32, a_ms: f32, b_ms: f32, limit_ms: f32) -> Self {
        if predicted_ms < a_ms {
            Band::Green
        } else if predicted_ms < b_ms {
            Band::Yellow
        } else if predicted_ms <= limit_ms {
            Band::Orange
        } else {
            Band::Red
        }
    }
}

/// Per-pipeline verdict, and the payload shape that rides `hot_reload`
/// telemetry / the RPC reply so the authoring agent self-corrects on
/// performance, not just compile errors.
#[derive(Debug, Clone, Serialize)]
pub struct KeyVerdict {
    pub key: String,
    /// Effect name (for humans/logs; keys are content hashes).
    pub label: String,
    pub predicted_p95_ms: f32,
    pub band: String,
    /// 160-px JPEG of the probe target's last frame, base64.
    pub thumbnail_b64: Option<String>,
    /// shader-memory P2, for an effect with `fn prepare`: its bake over the whole canvas
    /// at full resolution, in GPU ms (predicted from tiles at half resolution), and the
    /// frames the engine spreads it over (one ≤ 2 ms tile per frame). A layer's bake
    /// covers its box, so it is usually cheaper. Over 1 s it is refused.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prepare_ms: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prepare_tiles: Option<u32>,
    /// The same as a cost per full-resolution pixel (ns), for the engine's tiler.
    #[serde(skip)]
    pub prepare_ns_per_px: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct SessionResult {
    /// Fixed-floor measurement from this session's calibration item (if it
    /// ran one). The caller stores it for future sessions.
    pub measured_overhead_ms: Option<f32>,
    pub verdicts: Vec<KeyVerdict>,
    /// Worst band across all probed pipelines — red anywhere refuses the
    /// whole apply.
    pub worst_band: Band,
    /// Highest predicted p95 across pipelines (the headline number).
    pub worst_predicted_ms: f32,
    /// Labels of the items no frame was measured for (their pipeline left the
    /// cache, or every timing readback was lost). Each is red: the probe fails
    /// closed, it never clears a shader it didn't see run.
    pub unmeasured: Vec<String>,
}

// ---------- session ----------

/// What the caller (Core) supplies per new pipeline: the cache key, a human
/// label, and a fully-built pessimistic uniform payload.
pub struct ProbeItemSpec {
    pub key: String,
    /// Where the pipeline under test sits in `pipeline_cache`: a holding key,
    /// because a pipeline under the real `key` means "cleared to enter".
    pub cache_key: String,
    pub label: String,
    pub layer_params: LayerParamsGpu,
    /// shader-memory K13: a memory effect's steps and scale (its descriptor's), so
    /// the probe prices every step at its size.
    pub memory: crate::effects::MemoryShape,
    /// Read back a JPEG for the verdict (the background warm-up has no reader
    /// for it, so it skips the cost).
    pub thumbnail: bool,
}

struct ProbeItem {
    key: String,
    cache_key: String,
    label: String,
    calibration: bool,
    thumbnail: bool,
    frames_total: u32,
    /// Frames handed to the GPU / measured (or lost) so far.
    frames_submitted: u32,
    frames_done: u32,
    /// Draws per measured frame — grown during warmup on the wall clock, then fixed.
    draws: u32,
    /// Every frame's time in arrival order (warmup included; `p95` skips it).
    samples: Vec<f32>,
    /// A single draw costs a frame at full resolution: judged on a short run.
    heavy: bool,
    /// A frame or tile outlived [`WAIT_TIMEOUT`]: red, nothing more is sent.
    timed_out: bool,
    /// Its frames ended with no measured sample past warmup: red, reported by name.
    unmeasured: bool,
    bind_group: wgpu::BindGroup,
    /// shader-memory K7: an effect with `update` is priced with it. Its update runs
    /// over the whole probe canvas (the pessimistic box) into this pair, once per
    /// draw, before the effect: `(bind group reading the other texture, target)` per
    /// texture, ping-ponged.
    memory: Option<ProbeMemory>,
    /// shader-memory K12: an effect with `tick` is priced with it, once per draw
    /// before its updates (64 fragments: a fixed cost).
    slots: Option<crate::memory::Slots>,
    /// shader-memory P2: its `fn prepare` priced in growing tiles once its frames are
    /// done (`None` without one).
    prepare: Option<ProbePrepare>,
    /// Kept alive for the bind group.
    _layer_buffer: wgpu::Buffer,
    p95_ms: Option<f32>,
    thumb: Thumb,
    thumbnail_b64: Option<String>,
}

impl ProbeItem {
    /// Frames this item needs (fewer once it reads heavy).
    fn needed(&self) -> u32 {
        if self.heavy {
            (HEAVY_WARMUP + HEAVY_SAMPLES).min(self.frames_total)
        } else {
            self.frames_total
        }
    }

    fn warmup(&self) -> u32 {
        if self.heavy {
            HEAVY_WARMUP
        } else {
            PROBE_WARMUP
        }
    }

    /// One measured frame (`ms` for `draws` draws). Batching (wall clock only)
    /// and the heavy cut-off look at it.
    fn note_frame(&mut self, ms: f32, floor_ms: f32, batching: bool) {
        let warming = self.frames_done < PROBE_WARMUP;
        self.samples.push(ms);
        self.frames_done += 1;
        if self.calibration {
            return;
        }
        if self.draws == 1 && ms - floor_ms > HEAVY_FRAME_MS {
            self.heavy = true;
        }
        if batching && warming && self.draws < MAX_DRAWS && ms < floor_ms + BATCH_TARGET.as_secs_f32() * 1000.0 {
            self.draws *= 2;
        }
    }

    /// The frame outlived the wait cap: the verdict is red, from the time it took.
    fn note_timeout(&mut self, waited: Duration) {
        log::warn!(
            "probe [{}]: one frame took over {} ms — refusing it, and the probe stops feeding the GPU until it drains",
            self.label,
            WAIT_TIMEOUT.as_millis()
        );
        self.timed_out = true;
        self.draws = 1;
        self.p95_ms = Some((waited.as_secs_f32() * 1000.0).max(WAIT_TIMEOUT.as_secs_f32() * 1000.0));
        if let Some(prep) = self.prepare.as_mut() {
            prep.samples = PREPARE_SAMPLES;
        }
    }

    /// The last measured frame's cost per frame, if any (what the next one will take).
    fn last_ms(&self) -> Option<f32> {
        self.samples.last().copied()
    }
}

/// An item's verdict picture, read back without blocking.
enum Thumb {
    NotYet,
    Reading(Readback),
    Done,
}

/// An in-flight probe run: renders items' frames in small per-iteration
/// slices so live frames keep flowing (see `STEP_BUDGET`).
pub struct ProbeSession {
    items: Vec<ProbeItem>,
    current: usize,
    target_texture: wgpu::Texture,
    target_view: wgpu::TextureView,
    probe_w: u32,
    probe_h: u32,
    /// full_px / probe_px — the fragment-cost scale factor.
    ratio: f32,
    frame_buf: wgpu::Buffer,
    /// The fixed per-frame floor as last known (a calibration item in this
    /// session replaces it). Batching targets time above it: on a loaded
    /// machine the floor alone can pass `BATCH_TARGET`, a cheap shader would
    /// never batch, and its timer noise would be scaled by the pixel ratio.
    floor_ms: f32,
    /// GPU timestamps (`None`: the wall clock).
    stamps: Option<Stamps>,
    /// A frame outlived the wait cap (or a drain did): nothing new goes to the GPU
    /// until it has passed this marker submit.
    wedged: Option<wgpu::SubmissionIndex>,
    /// Render-thread time the last `step` took (the host's slack check).
    last_step: Duration,
}

impl ProbeSession {
    /// `calibrate` prepends a trivial-shader run to measure the fixed floor
    /// (the caller passes true when it has no stored overhead yet). The
    /// `PROBE_NULL_KEY` pipeline must already be in the cache when set.
    pub fn new(
        gpu: &GpuContext,
        full_w: u32,
        full_h: u32,
        specs: Vec<ProbeItemSpec>,
        calibrate: bool,
        floor_ms: f32,
    ) -> Self {
        let probe_w = (full_w / 2).max(1);
        let probe_h = (full_h / 2).max(1);
        let ratio = (full_w as f32 * full_h as f32) / (probe_w as f32 * probe_h as f32);

        let target_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("probe scratch target"),
            size: wgpu::Extent3d {
                width: probe_w,
                height: probe_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COMPOSITE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Probe frames evaluate against their own FrameState so the live
        // legs' shared uniform never sees the pessimistic values.
        let frame_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("probe frame state"),
            contents: bytemuck::bytes_of(&pessimistic_frame_state(0, probe_w, probe_h)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let mut items = Vec::new();
        if calibrate {
            items.push(Self::build_item(
                gpu,
                &frame_buf,
                ProbeItemSpec {
                    key: PROBE_NULL_KEY.to_string(),
                    cache_key: PROBE_NULL_KEY.to_string(),
                    label: "calibration".to_string(),
                    thumbnail: false,
                    memory: crate::effects::MemoryShape::ONE,
                    layer_params: LayerParamsGpu::build(
                        0,
                        0,
                        &crate::gpu::RegionIdentity {
                            region_seed: 0.0,
                            region_index: 0,
                            region_count: 1,
                            centroid_uv: [0.5, 0.5],
                            bbox_uv: [0.0, 0.0, 1.0, 1.0],
                        },
                        &[],
                        &[],
                    ),
                },
                true,
            ));
        }
        for spec in specs {
            items.push(Self::build_item(gpu, &frame_buf, spec, false));
        }

        Self {
            items,
            current: 0,
            target_texture,
            target_view,
            probe_w,
            probe_h,
            ratio,
            frame_buf,
            floor_ms,
            stamps: gpu.timestamps_supported.then(|| Stamps::new(&gpu.device, &gpu.queue)),
            wedged: None,
            last_step: Duration::ZERO,
        }
    }

    fn build_item(
        gpu: &GpuContext,
        frame_buf: &wgpu::Buffer,
        spec: ProbeItemSpec,
        calibration: bool,
    ) -> ProbeItem {
        // `region_sdf` reads its atlas, as it does once a shape lands.
        let mut layer_params = spec.layer_params;
        layer_params.sdf = [0.0, 1.0, 1.0, 0.0];
        let has_update = gpu.pipeline_cache.get(&spec.cache_key).is_some_and(|p| p.update.is_some());
        let has_prepare = gpu.pipeline_cache.get(&spec.cache_key).is_some_and(|p| p.prepare.is_some());
        if has_update {
            // Past the first update, so an effect that seeds at age 0 is priced running.
            layer_params = layer_params.with_memory([0.0, 0.0, 1.0, 1.0], PROBE_WARMUP, false, spec.memory.scale_code);
        }
        let has_tick = gpu.pipeline_cache.get(&spec.cache_key).is_some_and(|p| p.tick.is_some());
        if has_tick {
            // Past the first tick too (K12).
            layer_params = layer_params.with_slots(PROBE_WARMUP);
        }
        let layer_buffer = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("probe layer params [{}]", spec.label)),
            contents: bytemuck::bytes_of(&layer_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let (probe_w, probe_h) = ((gpu.composite_width / 2).max(1), (gpu.composite_height / 2).max(1));
        let slots = has_tick.then(|| crate::memory::Slots::new(gpu, &spec.label));
        let slots_view = slots.as_ref().map(|s| s.view(0));
        let memory = has_update.then(|| {
            // K13: the pair at the effect's scale, `steps` updates per draw.
            let div = spec.memory.divisor();
            let pair = crate::memory::Memory::new(gpu, (probe_w.div_ceil(div), probe_h.div_ceil(div)), &spec.label, false);
            let read = |k: usize| {
                crate::gpu::layer_bind_group(
                    gpu,
                    &format!("probe bg [{}] memory {k}", spec.label),
                    frame_buf.as_entire_buffer_binding(),
                    layer_buffer.as_entire_buffer_binding(),
                    None,
                    None,
                    crate::gpu::PassTextures { feedback: Some(pair.view(k)), slots: slots_view, ..Default::default() },
                )
            };
            ProbeMemory { reads: [read(0), read(1)], pair, steps: spec.memory.steps.max(1) }
        });
        let bind_group = crate::gpu::layer_bind_group(
            gpu,
            &format!("probe bg [{}]", spec.label),
            frame_buf.as_entire_buffer_binding(),
            layer_buffer.as_entire_buffer_binding(),
            None,
            None,
            crate::gpu::PassTextures { feedback: memory.as_ref().map(|m| m.pair.view(0)), slots: slots_view, ..Default::default() },
        );
        ProbeItem {
            key: spec.key,
            cache_key: spec.cache_key,
            label: spec.label,
            calibration,
            thumbnail: spec.thumbnail,
            frames_total: if calibration {
                CALIBRATION_FRAMES
            } else {
                PROBE_FRAMES
            },
            frames_submitted: 0,
            frames_done: 0,
            draws: 1,
            samples: Vec::with_capacity(PROBE_FRAMES as usize),
            heavy: false,
            timed_out: false,
            unmeasured: false,
            bind_group,
            memory,
            slots,
            prepare: has_prepare.then_some(ProbePrepare { tile_px: PREPARE_FIRST_PX, best_ns: None, samples: 0, in_flight: false }),
            _layer_buffer: layer_buffer,
            p95_ms: None,
            thumb: Thumb::NotYet,
            thumbnail_b64: None,
        }
    }

    /// Cache keys under test — kept alive by the §5.6 pipeline GC while the
    /// session is in flight.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.items.iter().map(|i| i.cache_key.as_str())
    }

    /// `(real key, holding key)` of each pipeline under test (no calibration).
    pub fn probed(&self) -> impl Iterator<Item = (&str, &str)> {
        self.items
            .iter()
            .filter(|i| !i.calibration)
            .map(|i| (i.key.as_str(), i.cache_key.as_str()))
    }

    /// What the next `step` is expected to cost, for the host's slack check:
    /// `(ms, on_gpu)`. With timestamps a step costs the render thread next to
    /// nothing, so it is the GPU ms of the frame it would send; on the wall
    /// clock, the render-thread time the last step took. `None` = unknown.
    pub fn next_step_cost(&self) -> Option<(f32, bool)> {
        if self.stamps.is_some() {
            return Some((self.items.get(self.current)?.last_ms()?, true));
        }
        (self.last_step > Duration::ZERO).then(|| (self.last_step.as_secs_f32() * 1000.0, false))
    }

    /// Advance the probe by one slice. Returns true once every item has finished
    /// (call `finalize` then). Never waits on the GPU with timestamps; on the wall
    /// clock each wait is capped at [`WAIT_TIMEOUT`]. `timer` (perf PM2) is credited
    /// with the probe's GPU time for `perf.gpu.probe`.
    pub fn step(
        &mut self,
        gpu: &GpuContext,
        mut timer: Option<&mut crate::gpu_timing::GpuTimer>,
        budget: Duration,
    ) -> bool {
        let started = Instant::now();
        // Non-blocking: fires the callbacks of maps whose work has finished.
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        if self.stamps.is_some() {
            self.collect(gpu, timer.as_deref_mut());
        }
        if let Some(marker) = self.wedged.clone() {
            // Nothing new goes to the GPU until it is past the stuck work; what's
            // already decided still finishes.
            if passed(&gpu.device, marker) {
                self.wedged = None;
            }
        }
        while let Some(item) = self.items.get_mut(self.current) {
            if item.p95_ms.is_none() {
                if item.frames_done < item.needed() && !item.timed_out {
                    if self.wedged.is_some() {
                        break;
                    }
                    // Frames still to measure: send what fits, then yield.
                    if self.stamps.is_some() {
                        self.send_stamped_frames(gpu, budget);
                        break;
                    }
                    if !self.wall_frame(gpu, started, budget) {
                        break;
                    }
                    continue;
                }
                let item = &mut self.items[self.current];
                if !item.timed_out {
                    let warmup = item.warmup().min(item.samples.len() as u32) as usize;
                    // GPU time only grows under contention (another app's or
                    // agent's work interleaves on the GPU), so the median is the
                    // shader's cost; the wall clock keeps the p95 its bands were
                    // tuned on.
                    let q = if self.stamps.is_some() { 0.5 } else { 0.95 };
                    let measured = quantile(&item.samples[warmup..], q);
                    item.unmeasured = measured.is_none();
                    // 0 only ends the measuring state; `finalize` reads `unmeasured`.
                    item.p95_ms = Some(measured.unwrap_or(0.0));
                }
                if item.calibration && !item.unmeasured {
                    self.floor_ms = item.p95_ms.unwrap_or(self.floor_ms);
                }
                continue;
            }
            if !self.step_thumbnail(gpu) {
                break;
            }
            match self.step_prepare(gpu, started, budget) {
                Some(true) => continue,
                Some(false) => break,
                None => self.current += 1,
            }
        }
        self.last_step = started.elapsed();
        self.current >= self.items.len()
    }

    /// Timestamps: send the current item's frames while the GPU ms in flight fit
    /// the budget. A frame of unknown cost goes only onto an empty queue, so a
    /// runaway shader has one frame in flight, never a train of them.
    fn send_stamped_frames(&mut self, gpu: &GpuContext, budget: Duration) {
        let budget_ms = budget.as_secs_f32() * 1000.0;
        let Some(stamps) = self.stamps.as_mut() else { return };
        let item = &mut self.items[self.current];
        let Some(pipeline) = gpu.pipeline_cache.get(&item.cache_key) else {
            // Should be unreachable (the caller compiled before probing); end the
            // item with no samples rather than wedging the session: it reads unmeasured.
            log::warn!("probe: pipeline {} vanished from cache — skipping", item.cache_key);
            item.frames_done = item.frames_total;
            return;
        };
        while item.frames_submitted < item.needed() {
            let est = item.last_ms();
            let in_flight = stamps.in_flight_ms();
            if stamps.busy() > 0 && est.is_none_or(|ms| in_flight + ms > budget_ms) {
                return;
            }
            let Some(slot) = stamps.free_slot() else { return };
            gpu.queue.write_buffer(
                &self.frame_buf,
                0,
                bytemuck::bytes_of(&pessimistic_frame_state(item.frames_submitted, self.probe_w, self.probe_h)),
            );
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("probe frame encoder") });
            encode_frame(
                &mut encoder,
                &self.target_view,
                pipeline,
                &item.bind_group,
                item.memory.as_ref(),
                item.slots.as_ref(),
                1,
                Some(&stamps.slots[slot].set),
            );
            stamps.encode_resolve(&mut encoder, slot);
            gpu.queue.submit(std::iter::once(encoder.finish()));
            stamps.sent(slot, InFlight { item: self.current, what: Use::Frame, submitted: Instant::now(), est_ms: est.unwrap_or(0.0) });
            item.frames_submitted += 1;
        }
    }

    /// Wall clock: one measured frame if it fits the step (drain, submit, wait,
    /// each wait capped). False = yield to the live frame.
    fn wall_frame(&mut self, gpu: &GpuContext, started: Instant, budget: Duration) -> bool {
        let item = &mut self.items[self.current];
        let Some(pipeline) = gpu.pipeline_cache.get(&item.cache_key) else {
            log::warn!("probe: pipeline {} vanished from cache — skipping", item.cache_key);
            item.frames_done = item.frames_total;
            return true;
        };
        // At least one frame per step; another only if it fits what's left.
        let last = item.last_ms().map_or(Duration::ZERO, |ms| Duration::from_secs_f32(ms / 1000.0));
        if started.elapsed() > Duration::from_micros(300) && started.elapsed() + last > budget {
            return false;
        }
        // Write the (animated) pessimistic frame state, drain whatever the live
        // leg left on the queue (or its cost lands in this sample), render, then
        // wait for the GPU. The wait is the measurement.
        gpu.queue.write_buffer(
            &self.frame_buf,
            0,
            bytemuck::bytes_of(&pessimistic_frame_state(item.frames_done, self.probe_w, self.probe_h)),
        );
        if !wait_bounded(&gpu.device) {
            // The live leg (or an earlier probe frame) still has the GPU: not this
            // shader's sample. Try again next iteration.
            self.wedged = Some(gpu.queue.submit(std::iter::empty()));
            return false;
        }
        let t0 = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("probe frame encoder") });
        encode_frame(&mut encoder, &self.target_view, pipeline, &item.bind_group, item.memory.as_ref(), item.slots.as_ref(), item.draws, None);
        gpu.queue.submit(std::iter::once(encoder.finish()));
        item.frames_submitted += 1;
        if !wait_bounded(&gpu.device) {
            item.note_timeout(t0.elapsed());
            self.wedged = Some(gpu.queue.submit(std::iter::empty()));
            return false;
        }
        item.note_frame(t0.elapsed().as_secs_f32() * 1000.0, self.floor_ms, true);
        true
    }

    /// The current item's thumbnail: started once its frames are done, read on a
    /// later iteration. True when there's nothing (more) to wait for.
    fn step_thumbnail(&mut self, gpu: &GpuContext) -> bool {
        let item = &mut self.items[self.current];
        if !item.thumbnail || item.timed_out {
            return true;
        }
        match &item.thumb {
            Thumb::Done => true,
            Thumb::NotYet if self.wedged.is_some() => false,
            Thumb::NotYet => {
                // The pipeline blends additively, so a batched frame is
                // `draws`× too bright: re-render one draw for the picture.
                let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("probe thumbnail encoder") });
                if item.draws > 1 {
                    if let Some(pipeline) = gpu.pipeline_cache.get(&item.cache_key) {
                        encode_frame(&mut encoder, &self.target_view, pipeline, &item.bind_group, item.memory.as_ref(), item.slots.as_ref(), 1, None);
                    }
                }
                item.thumb = Thumb::Reading(Readback::start(gpu, encoder, &self.target_texture, [0, 0, self.probe_w, self.probe_h]));
                false
            }
            Thumb::Reading(rb) => match rb.poll() {
                Mapped::Pending if rb.started.elapsed() < WAIT_TIMEOUT => false,
                Mapped::Ready => {
                    use base64::Engine;
                    item.thumbnail_b64 = rb.jpeg(160).map(|(jpeg, _, _)| base64::engine::general_purpose::STANDARD.encode(jpeg));
                    item.thumb = Thumb::Done;
                    true
                }
                _ => {
                    item.thumb = Thumb::Done;
                    true
                }
            },
        }
    }

    /// shader-memory P2: the current item's bake, one timed tile at a time.
    /// `Some(true)` = a tile ran and another may follow this step, `Some(false)` =
    /// yield, `None` = the item is finished.
    fn step_prepare(&mut self, gpu: &GpuContext, started: Instant, budget: Duration) -> Option<bool> {
        let item = &mut self.items[self.current];
        let pipeline = gpu.pipeline_cache.get(&item.cache_key).and_then(|p| p.prepare.as_ref());
        let (Some(prep), Some(pipeline)) = (item.prepare.as_mut().filter(|p| p.samples < PREPARE_SAMPLES), pipeline) else {
            return None;
        };
        if prep.in_flight || self.wedged.is_some() {
            return Some(false);
        }
        let rows = ((prep.tile_px / self.probe_w as u64) as u32).clamp(1, self.probe_h);
        if let Some(stamps) = self.stamps.as_mut() {
            // GPU time, read back on a later iteration (no floor to take off).
            if stamps.busy() > 0 {
                return Some(false);
            }
            let Some(slot) = stamps.free_slot() else { return Some(false) };
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("probe prepare encoder") });
            let set = &stamps.slots[slot].set;
            encode_prepare(
                &mut encoder,
                &self.target_view,
                pipeline,
                &item.bind_group,
                [self.probe_w, rows],
                Some(set),
            );
            stamps.encode_resolve(&mut encoder, slot);
            gpu.queue.submit(std::iter::once(encoder.finish()));
            stamps.sent(slot, InFlight { item: self.current, what: Use::Prepare { rows }, submitted: Instant::now(), est_ms: 0.0 });
            prep.in_flight = true;
            return Some(false);
        }
        if started.elapsed() > Duration::from_micros(300) && started.elapsed() > budget {
            return Some(false);
        }
        if !wait_bounded(&gpu.device) {
            self.wedged = Some(gpu.queue.submit(std::iter::empty()));
            return Some(false);
        }
        let t0 = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("probe prepare encoder") });
        encode_prepare(&mut encoder, &self.target_view, pipeline, &item.bind_group, [self.probe_w, rows], None);
        gpu.queue.submit(std::iter::once(encoder.finish()));
        if !wait_bounded(&gpu.device) {
            prep.note_timeout(rows, self.probe_w);
            self.wedged = Some(gpu.queue.submit(std::iter::empty()));
            return Some(false);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        prep.note_tile(ms, self.floor_ms as f64, rows, self.probe_w, self.probe_h);
        Some(true)
    }

    /// Timestamps: hand finished readbacks to their items; a frame still on the
    /// GPU past the wait cap turns its item red.
    fn collect(&mut self, gpu: &GpuContext, mut timer: Option<&mut crate::gpu_timing::GpuTimer>) {
        let Some(stamps) = self.stamps.as_mut() else { return };
        for slot in 0..stamps.slots.len() {
            let Some(flight) = stamps.slots[slot].busy else { continue };
            let ms = match stamps.slots[slot].map.poll() {
                Mapped::Pending => {
                    let waited = flight.submitted.elapsed();
                    if waited > WAIT_TIMEOUT && flight.item != ABANDONED {
                        if let Some(item) = self.items.get_mut(flight.item) {
                            match flight.what {
                                Use::Frame if item.p95_ms.is_none() => item.note_timeout(waited),
                                Use::Frame => {}
                                Use::Prepare { rows } => {
                                    if let Some(prep) = item.prepare.as_mut() {
                                        prep.in_flight = false;
                                        prep.note_timeout(rows, self.probe_w);
                                    }
                                }
                            }
                        }
                        // Still on the GPU: the slot stays taken (and the session
                        // sends nothing) until it lands, but nothing reads it.
                        stamps.slots[slot].busy = Some(InFlight { item: ABANDONED, ..flight });
                        self.wedged = Some(gpu.queue.submit(std::iter::empty()));
                    }
                    continue;
                }
                Mapped::Ready => stamps.read(slot),
                Mapped::Failed => None,
            };
            stamps.release(slot);
            if let (Some(ms), Some(t)) = (ms, timer.as_deref_mut()) {
                t.note_probe_ns((ms * 1e6) as u64);
            }
            let Some(item) = self.items.get_mut(flight.item) else { continue };
            if item.timed_out {
                continue;
            }
            match flight.what {
                // A lost readback still counts as a frame, or the item never ends.
                Use::Frame if item.p95_ms.is_none() => match ms {
                    Some(ms) => item.note_frame(ms as f32, self.floor_ms, false),
                    None => item.frames_done += 1,
                },
                Use::Frame => {}
                Use::Prepare { rows } => {
                    if let Some(prep) = item.prepare.as_mut() {
                        prep.in_flight = false;
                        match ms {
                            Some(ms) => prep.note_tile(ms, 0.0, rows, self.probe_w, self.probe_h),
                            None => prep.samples += 1,
                        }
                    }
                }
            }
        }
    }

    /// Compute verdicts. `stored_overhead_ms` is the caller's remembered
    /// calibration floor; a calibration item in this session supersedes it.
    pub fn finalize(self, stored_overhead_ms: Option<f32>, thresholds: &ProbeThresholds) -> SessionResult {
        let measured_overhead_ms = self
            .items
            .iter()
            .find(|i| i.calibration && !i.unmeasured)
            .and_then(|i| i.p95_ms);
        let overhead = measured_overhead_ms.or(stored_overhead_ms).unwrap_or(0.0);

        let mut verdicts = Vec::new();
        let mut worst_band = Band::Green;
        let mut worst_predicted = 0.0f32;
        let mut unmeasured = Vec::new();
        for item in self.items.into_iter().filter(|i| !i.calibration) {
            let measured = item.p95_ms.unwrap_or(0.0);
            let predicted = predict(overhead, measured, item.draws, self.ratio);
            let band = if item.unmeasured {
                log::warn!("probe [{}]: no frame could be measured — refusing it", item.label);
                unmeasured.push(item.label.clone());
                Band::Red
            } else {
                thresholds.band(predicted)
            };
            worst_band = worst_band.max(band);
            worst_predicted = worst_predicted.max(predicted);
            log::info!(
                "probe [{}]: measured {:.3} ms (min {:.3}) for {} draw(s) @ half res ({}{}) → predicted {:.2} ms full res ({})",
                item.label,
                measured,
                item.samples.iter().copied().fold(f32::INFINITY, f32::min),
                item.draws,
                if self.stamps.is_some() { "gpu" } else { "wall" },
                if item.heavy { ", heavy: short run" } else { "" },
                predicted,
                band.as_str()
            );
            // Cost per pixel doesn't change with resolution: the full canvas has `ratio`×
            // the probe's pixels.
            let prepare_ns = item.prepare.as_ref().and_then(|p| p.best_ns);
            let prepare_ms = prepare_ns.map(|ns| (ns * self.probe_w as f64 * self.probe_h as f64 * self.ratio as f64 / 1e6) as f32);
            if let Some(ms) = prepare_ms {
                log::info!("probe [{}]: prepare ≈ {ms:.1} ms over the full canvas", item.label);
            }
            verdicts.push(KeyVerdict {
                key: item.key,
                label: item.label,
                predicted_p95_ms: predicted,
                band: band.as_str().to_string(),
                thumbnail_b64: item.thumbnail_b64,
                prepare_ms,
                prepare_tiles: prepare_ms.map(|ms| (ms as f64 / crate::prepare::TILE_TARGET_MS).ceil().max(1.0) as u32),
                prepare_ns_per_px: prepare_ns,
            });
        }
        SessionResult {
            measured_overhead_ms,
            verdicts,
            worst_band,
            worst_predicted_ms: worst_predicted,
            unmeasured,
        }
    }
}

// ---------- GPU timestamps ----------

/// Readback slots: a frame's begin/end pair each. Enough for a cheap shader's
/// frames to fill a step budget.
const STAMP_SLOTS: usize = 8;

#[derive(Debug, Clone, Copy)]
enum Use {
    Frame,
    Prepare { rows: u32 },
}

/// [`InFlight::item`] of a slot that outlived the wait cap: its result is ignored.
const ABANDONED: usize = usize::MAX;

#[derive(Debug, Clone, Copy)]
struct InFlight {
    item: usize,
    what: Use,
    submitted: Instant,
    /// Expected GPU ms (the item's last frame; 0 = unknown).
    est_ms: f32,
}

struct StampSlot {
    set: wgpu::QuerySet,
    readback: wgpu::Buffer,
    map: MapFlag,
    busy: Option<InFlight>,
}

/// The session's own timestamp queries (the `GpuTimer` pattern in
/// `gpu_timing.rs`, but every probe frame timed, not one frame in 30): one
/// query pair + readback per slot, resolved in the frame's own encoder, mapped
/// after its submit, read on a later step.
struct Stamps {
    slots: Vec<StampSlot>,
    resolve: wgpu::Buffer,
    period_ns: f64,
}

impl Stamps {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let slots = (0..STAMP_SLOTS)
            .map(|i| StampSlot {
                set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some(&format!("probe timestamps {i}")),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("probe timestamp readback {i}")),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                map: MapFlag::default(),
                busy: None,
            })
            .collect();
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe timestamp resolve"),
            size: wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT * STAMP_SLOTS as u64,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self { slots, resolve, period_ns: queue.get_timestamp_period() as f64 }
    }

    fn free_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| s.busy.is_none())
    }

    fn busy(&self) -> usize {
        self.slots.iter().filter(|s| s.busy.is_some()).count()
    }

    fn in_flight_ms(&self) -> f32 {
        self.slots.iter().filter_map(|s| s.busy).map(|f| f.est_ms).sum()
    }

    fn encode_resolve(&self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
        let at = slot as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
        encoder.resolve_query_set(&self.slots[slot].set, 0..2, &self.resolve, at);
        encoder.copy_buffer_to_buffer(&self.resolve, at, &self.slots[slot].readback, 0, 16);
    }

    /// After the submit that carried the slot's passes: start its readback.
    fn sent(&mut self, slot: usize, flight: InFlight) {
        let s = &mut self.slots[slot];
        s.map.request(&s.readback);
        s.busy = Some(flight);
    }

    /// The mapped pair in ms (`None`: unwritten or garbage).
    fn read(&self, slot: usize) -> Option<f64> {
        let s = &self.slots[slot];
        let ms = s.readback.slice(..).get_mapped_range().ok().and_then(|pair| crate::prepare::pair_ms(&pair, self.period_ns));
        s.readback.unmap();
        ms
    }

    fn release(&mut self, slot: usize) {
        self.slots[slot].busy = None;
    }
}

// ---------- uniforms ----------

/// Worst-case FrameState for probe frames: audio pinned to 1.0 (a shader
/// that scales work with signal probes at full blast), clock phases animated
/// across frames so time-dependent branches execute.
fn pessimistic_frame_state(frame_idx: u32, w: u32, h: u32) -> FrameStateGpu {
    let t = frame_idx as f32 / 60.0;
    FrameStateGpu {
        time: t,
        bar_phase: (t / 2.0).fract(),
        beat_phase: (t * 2.0).fract(),
        bpm: 120.0,
        audio_low: 1.0,
        audio_mid: 1.0,
        audio_high: 1.0,
        onset_low: 1.0,
        onset_mid: 1.0,
        onset_high: 1.0,
        // Every surface read takes its tapping branch: all maps, both photos, depth, relief.
        depth_bound: 1.0,
        dt: 1.0 / 60.0,
        resolution: [w as f32, h as f32, 0.0, 0.0],
        surface_flags: [u32::MAX, 1, 1, 1],
        wall: [0.18, 2.5, 1.0, 0.0],
        beats: t * 2.0,
        _pad: [0.0; 3],
    }
}

/// The value a probed dial is pinned at, before any layer value: a mode dial (`ui.options`) at its descriptor default — its *last*
/// option is an arbitrary pick, not the worst case (surfaceWarp probed in Trip
/// read 23 ms in a show that only ever played Ripple), and the saved verdict
/// must not depend on whichever layer probed first; a continuous dial at its
/// descriptor `max` ("worst case at this venue"). `None` = no pin: the
/// layer's value, audio pinned ([`pessimistic_scalar`]).
pub fn pinned_dial(meta: &crate::effects::ScalarMeta, default: f32) -> Option<f32> {
    let mode = meta.ui.as_ref().and_then(|u| u.get("options")).is_some_and(|o| o.is_array());
    if mode {
        Some(default)
    } else {
        meta.max
    }
}

/// Pessimistic scalar for a probed param: its pin ([`pinned_dial`]) when it
/// has one, otherwise the current value evaluated with audio pinned to 1.0.
pub fn pessimistic_scalar(
    value: &ScalarValue,
    meta_max: Option<f32>,
    override_value: Option<f32>,
    sliders: &SliderBank,
) -> f32 {
    if let Some(m) = meta_max {
        return m;
    }
    if let Some(v) = override_value {
        return v;
    }
    match value {
        ScalarValue::Const(v) => *v,
        // Worst case for a remapped driver is whichever end is larger.
        ScalarValue::Mapped { from, to, .. } => from.max(*to),
        ScalarValue::Driver(d) => match d {
            DriverSpec::Const(v) => *v,
            DriverSpec::ClockBars { .. }
            | DriverSpec::ClockBeats { .. }
            | DriverSpec::ClockPhase { .. } => 1.0,
            DriverSpec::ClockTime => 3600.0,
            DriverSpec::AudioBand(_) => 1.0,
            DriverSpec::AudioOnset { .. } => 1.0,
            DriverSpec::AudioFeature { .. } => 1.0,
            DriverSpec::ClipEnergy(_) => 1.0,
            DriverSpec::UiSlider { name, default } => sliders.get(name).unwrap_or(*default),
        },
    }
}

/// Full-res frame prediction: the per-frame floor plus one draw's cost above
/// it, scaled by the pixel ratio. `measured` timed `draws` draws in one frame.
fn predict(overhead_ms: f32, measured_ms: f32, draws: u32, ratio: f32) -> f32 {
    overhead_ms + (measured_ms - overhead_ms).max(0.0) / draws.max(1) as f32 * ratio
}

// ---------- prepare ----------

/// shader-memory P2: a `prepare` is priced on growing tiles from this many pixels (at
/// half resolution), ×4 until a tile reads [`PREPARE_READABLE_MS`] of GPU time (wall
/// clock above the frame's floor without timestamp queries) and fills the GPU
/// ([`crate::prepare::THROUGHPUT_PX`]), or covers the probe canvas, then the best of
/// [`PREPARE_SAMPLES`] tiles. Why "fills the GPU": a long serial loop per pixel is
/// latency-bound, so a small tile takes about as long as a big one and its time per
/// pixel overstates the bake 50–250× (snowfall: 1024 px read 1.3 ms, priced its 22 ms
/// bake at ~6 s and refused it). A tile stops growing early only when the next one
/// could pass [`PREPARE_GROW_CAP_MS`]: a bake that heavy is refused on its price anyway.
/// Even a refused-heavy bake costs the live output a few ms per probe step.
const PREPARE_FIRST_PX: u64 = 256;
const PREPARE_READABLE_MS: f64 = 1.0;
const PREPARE_GROW_CAP_MS: f64 = 8.0;
const PREPARE_SAMPLES: u32 = 3;

/// A probed item's `fn prepare`: the tile size it reached and the best cost per pixel.
struct ProbePrepare {
    tile_px: u64,
    best_ns: Option<f64>,
    samples: u32,
    /// A timestamped tile is on the GPU (its readback lands on a later step).
    in_flight: bool,
}

impl ProbePrepare {
    /// One timed tile of `rows` × `w`: too small to read above `floor`, or to fill
    /// the GPU while a 4× tile stays affordable, grows the tile ×4; else it's a sample.
    fn note_tile(&mut self, ms: f64, floor: f64, rows: u32, w: u32, probe_h: u32) {
        let unreadable = ms < floor + PREPARE_READABLE_MS;
        let underfilled = (rows as u64 * w as u64) < crate::prepare::THROUGHPUT_PX
            && (ms - floor).max(0.0) * 4.0 <= PREPARE_GROW_CAP_MS;
        if (unreadable || underfilled) && rows < probe_h {
            self.tile_px *= 4;
        } else {
            let ns = (ms - floor).max(0.0) * 1e6 / (rows as f64 * w as f64);
            self.best_ns = Some(self.best_ns.map_or(ns, |b| b.min(ns)));
            self.samples += 1;
        }
    }

    /// A tile outlived the wait cap: priced at the cap, which refuses the bake.
    fn note_timeout(&mut self, rows: u32, w: u32) {
        let ns = WAIT_TIMEOUT.as_secs_f64() * 1e9 / (rows as f64 * w as f64);
        self.best_ns = Some(ns);
        self.samples = PREPARE_SAMPLES;
    }
}

/// One bake tile: `[w, rows]` from the top of the probe target.
fn encode_prepare(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    [w, rows]: [u32; 2],
    stamps: Option<&wgpu::QuerySet>,
) {
    // With stamps: a one-pixel fence first, timed end → end like a frame
    // ([`encode_frame`] says why).
    let passes: &[(u32, u32, Option<u32>)] = if stamps.is_some() { &[(1, 1, Some(0)), (w, rows, Some(1))] } else { &[(w, rows, None)] };
    for &(pw, ph, end) in passes {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("probe prepare tile"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: stamps.zip(end).map(|(set, i)| wgpu::RenderPassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(i),
            }),
        });
        pass.set_pipeline(pipeline);
        pass.set_scissor_rect(0, 0, pw, ph);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

// ---------- frames ----------

/// A probe item's memory: the texture pair and, per texture, the bind group that
/// reads the *other* one (what an update renders through).
struct ProbeMemory {
    pair: crate::memory::Memory,
    reads: [wgpu::BindGroup; 2],
    /// Updates per draw (K13's steps).
    steps: u32,
}

/// Encode one probe frame of `draws` fullscreen draws (cleared first), after its
/// ticks and memory updates. `stamps`: query 0 at the end of a one-pixel *fence*
/// pass encoded first, query 1 at the end of the effect pass; the sample is the
/// span between the two ends.
///
/// Why not the first pass's begin stamp: the frame queues behind the live frame,
/// and on a tile-based GPU (Apple) a pass's begin stamp fires when its vertex
/// stage starts, while the live frame's fragments still run. Measured on the M2
/// with a two-leg scene: `hueShift` read 6 ms at half res begin → end, every
/// library effect orange. A pass's *end* stamp fires when its fragments finish,
/// and fragments run in order, so the fence's end marks the moment the GPU is the
/// probe's (the `GpuTimer`'s "charged from the previous pass's end", gpu_timing.rs).
#[allow(clippy::too_many_arguments)]
fn encode_frame(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &crate::gpu::EffectPipeline,
    bind_group: &wgpu::BindGroup,
    memory: Option<&ProbeMemory>,
    slots: Option<&crate::memory::Slots>,
    draws: u32,
    stamps: Option<&wgpu::QuerySet>,
) {
    if let Some(set) = stamps {
        // One fragment of the effect itself: a pass with no draw gets no
        // end-of-fragment sample on Metal.
        let mut fence = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("probe fence"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(0),
            }),
        });
        fence.set_pipeline(pipeline);
        fence.set_bind_group(0, bind_group, &[]);
        fence.set_scissor_rect(0, 0, 1, 1);
        fence.draw(0..3, 0..1);
    }
    // K12: one tick per draw, before the updates, as a frame runs it.
    if let (Some(slots), Some(tick)) = (slots, pipeline.tick.as_ref()) {
        for _ in 0..draws {
            // The bind group reads texture 0; cost, not content, is the point.
            slots.encode_tick(encoder, 1, tick, bind_group, None);
        }
    }
    // `steps` full-canvas updates per draw (K13), ping-ponging (the effect then reads
    // texture 0, whichever frame wrote it last: cost, not content, is the point).
    if let (Some(m), Some(update)) = (memory, pipeline.update.as_ref()) {
        for d in 0..draws * m.steps {
            let k = (d % 2) as usize;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("probe memory update"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: m.pair.view(1 - k),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(update);
            pass.set_bind_group(0, &m.reads[k], &[]);
            pass.draw(0..3, 0..1);
        }
    }
    let timestamp_writes = stamps.map(|set| wgpu::RenderPassTimestampWrites {
        query_set: set,
        beginning_of_pass_write_index: None,
        end_of_pass_write_index: Some(1),
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("probe pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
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
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    for _ in 0..draws {
        pass.draw(0..3, 0..1);
    }
}

/// The `q` quantile (0..1) of `samples`, nearest-rank; `None` for none.
fn quantile(samples: &[f32], q: f32) -> Option<f32> {
    if samples.is_empty() {
        return None;
    }
    let mut v = samples.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((v.len() as f32) * q).clamp(0.0, (v.len() - 1) as f32) as usize;
    Some(v[idx])
}

// ---------- readback ----------

/// A texture rect copied into a mappable buffer, mapped without blocking: the
/// verdict thumbnail starts one at session end and reads it a step later.
struct Readback {
    buffer: wgpu::Buffer,
    map: MapFlag,
    bytes_per_row: u32,
    w: u32,
    h: u32,
    started: Instant,
}

impl Readback {
    /// Copy `rect` (`[x, y, w, h]`) of a composite-format texture at the end of
    /// `encoder`, submit it and start the map.
    fn start(gpu: &GpuContext, mut encoder: wgpu::CommandEncoder, texture: &wgpu::Texture, rect: [u32; 4]) -> Self {
        let [x, y, w, h] = rect;
        let bytes_per_row = (w * 8).div_ceil(256) * 256;
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe thumbnail readback"),
            size: (bytes_per_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(std::iter::once(encoder.finish()));
        let map = MapFlag::default();
        map.request(&buffer);
        Self { buffer, map, bytes_per_row, w, h, started: Instant::now() }
    }

    fn poll(&self) -> Mapped {
        self.map.poll()
    }

    /// The mapped pixels → a JPEG at most `target_w` wide, with its size. Call once mapped.
    fn jpeg(&self, target_w: u32) -> Option<(Vec<u8>, u32, u32)> {
        let jpeg = {
            let data = self.buffer.slice(..).get_mapped_range().ok()?;
            crate::telemetry::encode_jpeg_thumbnail(&data, self.w, self.h, self.bytes_per_row, target_w).ok()
        };
        self.buffer.unmap();
        jpeg
    }
}

/// Readback of `rect` (`[x, y, w, h]`) of a composite-format texture → a JPEG
/// at most `target_w` wide, with its size. Blocks, at most [`WAIT_TIMEOUT`]
/// (`effect.snapshot`: an operator's one-off, not a per-frame path).
pub(crate) fn read_jpeg(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    rect: [u32; 4],
    target_w: u32,
) -> Option<(Vec<u8>, u32, u32)> {
    let encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("probe thumbnail encoder") });
    let rb = Readback::start(gpu, encoder, texture, rect);
    if !wait_bounded(&gpu.device) {
        return None;
    }
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    if rb.poll() != Mapped::Ready {
        return None;
    }
    rb.jpeg(target_w)
}
#[cfg(test)]
mod tests {
    use super::*;

    /// A latency-bound bake (time flat in the tile size) is priced on a tile that fills
    /// the GPU, not on the first one that reads; a throughput-bound heavy one still
    /// prices early, before a tile could hitch the wall.
    #[test]
    fn prepare_prices_on_a_tile_that_fills_the_gpu() {
        let (w, h) = (688, 384);
        let price = |ms_at: &dyn Fn(u64) -> f64| {
            let mut p = ProbePrepare { tile_px: PREPARE_FIRST_PX, best_ns: None, samples: 0, in_flight: false };
            while p.samples < PREPARE_SAMPLES {
                let rows = ((p.tile_px / w as u64) as u32).clamp(1, h);
                p.note_tile(ms_at(rows as u64 * w as u64), 0.0, rows, w, h);
            }
            p.best_ns.unwrap() * (w * h) as f64 / 1e6 // ms over the probe canvas
        };
        let latency_bound = price(&|px| 1.3 + px as f64 * 20e-6); // 1.3 ms floor, 20 ns/px
        assert!(latency_bound < 30.0, "latency-bound bake priced at {latency_bound:.0} ms");
        let heavy = price(&|px| px as f64 * 1e-3); // 1 µs/px
        assert!((heavy - (w * h) as f64 * 1e-3).abs() < 1.0, "heavy bake priced at {heavy:.0} ms");
    }
    use crate::drivers::SliderBank;

    #[test]
    fn thresholds_validate_and_clamp() {
        let t = ProbeThresholds::new();
        assert_eq!(t.a_ms(), DEFAULT_A_MS);
        assert_eq!(t.b_ms(), DEFAULT_B_MS);
        assert!((t.limit_ms() - 33.33).abs() < 0.01);
        assert!(t.set(4.0, 10.0, 20.0).is_ok());
        assert_eq!(t.a_ms(), 4.0);
        assert!(t.set(10.0, 4.0, 20.0).is_err()); // A must be < B
        assert!(t.set(4.0, 30.0, 20.0).is_err()); // B must be < limit
        assert!(t.set(f32::NAN, 10.0, 20.0).is_err());
        assert!(t.set(-1.0, 10.0, 20.0).is_err());
        // Failed sets leave the previous values intact.
        assert_eq!(t.a_ms(), 4.0);
        assert_eq!(t.b_ms(), 10.0);
    }

    /// Red = two output frames: the automatic limit follows the display's refresh,
    /// an operator's limit stays put, and the Debug panel echoing the automatic
    /// limit back doesn't pin it.
    #[test]
    fn the_refuse_limit_tracks_the_frame_budget_until_the_operator_sets_one() {
        let t = ProbeThresholds::new();
        assert!(t.snapshot().limit_auto);
        t.set_frame_budget_ms(1000.0 / 120.0);
        assert!((t.limit_ms() - 16.67).abs() < 0.01);
        let shown = t.limit_ms();
        t.set(1.5, 3.0, shown).unwrap();
        assert!(t.snapshot().limit_auto, "echoing the shown limit keeps it automatic");
        t.set(1.5, 3.0, 25.0).unwrap();
        t.set_frame_budget_ms(1000.0 / 60.0);
        assert_eq!(t.limit_ms(), 25.0);
        assert!(!t.snapshot().limit_auto);
        // A sidecar round trip keeps the mode.
        let back = ProbeThresholds::new();
        back.restore(&t.snapshot());
        assert_eq!(back.limit_ms(), 25.0);
        let auto = ProbeThresholds::new();
        back.restore(&auto.snapshot());
        assert!(back.snapshot().limit_auto);
    }

    /// A mode dial is probed at its default, a continuous one at its max.
    #[test]
    fn mode_dials_pin_at_their_default_continuous_dials_at_max() {
        let meta = |ui: Option<serde_json::Value>| crate::effects::ScalarMeta {
            min: Some(0.0),
            max: Some(12.0),
            step: Some(1.0),
            unit: None,
            widget: None,
            ui,
            integrate: None,
            gates_blur: false,
        };
        let mode = meta(Some(serde_json::json!({ "options": ["A", "B", "Trip"], "section": "Warp" })));
        assert_eq!(pinned_dial(&mode, 5.0), Some(5.0));
        assert_eq!(pinned_dial(&meta(Some(serde_json::json!({ "section": "Warp" }))), 5.0), Some(12.0));
        assert_eq!(pinned_dial(&meta(None), 5.0), Some(12.0));
    }

    #[test]
    fn band_classification() {
        assert_eq!(Band::classify(2.9, 3.0, 8.0, 33.3), Band::Green);
        assert_eq!(Band::classify(3.0, 3.0, 8.0, 33.3), Band::Yellow);
        assert_eq!(Band::classify(8.0, 3.0, 8.0, 33.3), Band::Orange);
        assert_eq!(Band::classify(33.3, 3.0, 8.0, 33.3), Band::Orange);
        assert_eq!(Band::classify(33.4, 3.0, 8.0, 33.3), Band::Red);
        assert!(Band::Red > Band::Orange && Band::Orange > Band::Yellow && Band::Yellow > Band::Green);
    }

    #[test]
    fn pessimistic_scalars_pin_worst_case() {
        let sliders = SliderBank::new();
        sliders.set("glow", 0.4);
        // Descriptor max wins over everything.
        assert_eq!(
            pessimistic_scalar(&ScalarValue::Const(0.1), Some(2.0), Some(0.5), &sliders),
            2.0
        );
        // Override next.
        assert_eq!(
            pessimistic_scalar(&ScalarValue::Const(0.1), None, Some(0.5), &sliders),
            0.5
        );
        // Audio drivers pin to 1.0.
        assert_eq!(
            pessimistic_scalar(
                &ScalarValue::Driver(DriverSpec::AudioBand(crate::osc::AudioBand::Low)),
                None,
                None,
                &sliders
            ),
            1.0
        );
        // Sliders read their live value.
        assert_eq!(
            pessimistic_scalar(
                &ScalarValue::Driver(DriverSpec::UiSlider {
                    name: "glow".into(),
                    default: 0.0
                }),
                None,
                None,
                &sliders
            ),
            0.4
        );
    }

    #[test]
    fn prediction_divides_batched_draws() {
        // One draw: the old formula.
        assert_eq!(predict(1.0, 3.0, 1, 4.0), 9.0);
        // 32 draws of 0.25 ms above a 1 ms floor = one 0.25 ms draw.
        assert_eq!(predict(1.0, 9.0, 32, 4.0), 2.0);
        // Below the floor (timer noise) never predicts under it.
        assert_eq!(predict(1.3, 1.2, 8, 4.0), 1.3);
    }

    #[test]
    fn p95_of_samples() {
        let v: Vec<f32> = (1..=100).map(|i| i as f32).collect();
        assert_eq!(quantile(&v, 0.95), Some(96.0));
        assert_eq!(quantile(&v, 0.5), Some(51.0));
        assert_eq!(quantile(&[], 0.95), None);
    }
}
