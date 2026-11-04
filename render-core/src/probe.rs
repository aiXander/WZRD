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
//! Two amendments baked in (2026-07-12 design review):
//!
//! - **Overhead calibration.** At reduced res a probe frame is dominated by
//!   fixed per-frame cost (encode, submit, scheduling); naively multiplying
//!   that by the pixel ratio predicts red for shaders that are fine. The
//!   first session probes a trivial shader to measure the fixed floor, then
//!   `predicted = overhead + (measured − overhead) × full_px/probe_px`.
//!   Half res (4× ratio) keeps the correction small — quarter res was
//!   rejected because a 16× ratio amplifies calibration error.
//! - **Pessimistic driver values.** A shader whose cost scales with an
//!   audio-driven param probes cheap in silence and blows the budget on the
//!   first drop. Probe uniforms pin `audio.*` to 1.0 and take scalar params
//!   at their descriptor `max` where one exists (current value otherwise) —
//!   the probe answers "worst case at this venue", not "cost right now".
//!
//! Two more (2026-10-25, after the probe refused cheap library effects at
//! random — `kaleido` measured *below* the empty calibration shader while
//! `waveWarp` read red): a probe frame is timed on the wall clock, so
//!
//! - **Drain before timing.** The live leg's frame is usually still on the
//!   GPU queue when a probe frame is submitted; without a drain, its cost
//!   lands in the probe sample and is then multiplied by the pixel ratio.
//! - **Batched draws.** A cheap shader's real cost at half res is a few µs,
//!   far below the ~1 ms granularity of submit → wait wall time. Warmup
//!   doubles the draws per measured frame (up to `MAX_DRAWS`) while a frame
//!   stays under `BATCH_TARGET`, and finalize divides by that count, so
//!   timer noise shrinks by the same factor. Heavy shaders stay at 1–2
//!   draws, so a probe frame never costs the live output more than about
//!   twice the target.
//!
//! Verdict: each shader is judged alone, never against what else is running.
//! Three thresholds A < B < limit (predicted full-res p95, ms) give the cost
//! cue the operator reads: green (< A), yellow (A..B), orange (B..=limit), all
//! allowed in; whether a heavy one fits tonight is the operator's call, against
//! the live fps. Red (> limit) can't hold 30 fps even alone and is refused
//! entry, the only hard gate. Thresholds are venue state: they live in the §5.3
//! session sidecar, not scene.json, set via `probe.setThresholds`.
//!
//! Probe frames are **sequenced between live frames** (`ProbeSession::step`
//! consumes a few ms of budget per render-loop iteration), so a probe burst
//! costs the live output a few ms/frame, never a stall. Known residual
//! risk: an in-process probe cannot contain a shader that *hangs* the GPU
//! device — that class is the §5.11 recovery contract's job.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::drivers::{DriverSpec, ScalarValue, SliderBank};
use crate::gpu::{FrameStateGpu, GpuContext, LayerParamsGpu, COMPOSITE_FORMAT};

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

/// Draw batching (see the module doc): warmup doubles a probed item's
/// draws per frame while a frame's wall time stays under `BATCH_TARGET`.
/// Calibration always draws once — it measures the per-frame floor.
const MAX_DRAWS: u32 = 32;
const BATCH_TARGET: Duration = Duration::from_micros(2000);

/// Per-iteration probe budget — how much render-loop time a `step` call may
/// consume before yielding back to the live frame.
pub const STEP_BUDGET: Duration = Duration::from_micros(3500);
/// The same for the background warm-up (`Core::step_warm`), which only tests
/// while the projector output isn't on screen, so it can take more of a frame
/// and finish sooner. The preview keeps its frames.
pub const WARM_STEP_BUDGET: Duration = Duration::from_micros(8000);

// ---------- thresholds ----------

/// Operator thresholds A < B < limit (ms of predicted full-res p95). Atomics so the
/// WS thread writes inline (`probe.setThresholds`) and the render thread
/// reads lock-free, mirroring the §5.4 `Masters` pattern.
pub struct ProbeThresholds {
    a_ms: AtomicU32,
    b_ms: AtomicU32,
    limit_ms: AtomicU32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProbeThresholdsSnapshot {
    pub a_ms: f32,
    pub b_ms: f32,
    pub limit_ms: f32,
}

impl Default for ProbeThresholdsSnapshot {
    fn default() -> Self {
        // Library effects read 1.6–2.2 ms, of which ~1.6 is the fixed floor, so
        // green is "stacks freely". The limit is a whole 30 fps frame.
        Self { a_ms: 3.0, b_ms: 8.0, limit_ms: 33.3 }
    }
}

impl ProbeThresholds {
    pub fn new() -> Arc<Self> {
        let d = ProbeThresholdsSnapshot::default();
        Arc::new(Self {
            a_ms: AtomicU32::new(d.a_ms.to_bits()),
            b_ms: AtomicU32::new(d.b_ms.to_bits()),
            limit_ms: AtomicU32::new(d.limit_ms.to_bits()),
        })
    }

    /// Validate + store. Fails loudly on non-finite / non-positive / out of order.
    pub fn set(&self, a_ms: f32, b_ms: f32, limit_ms: f32) -> Result<()> {
        if !a_ms.is_finite() || !b_ms.is_finite() || !limit_ms.is_finite() {
            bail!("thresholds must be finite");
        }
        if a_ms <= 0.0 || b_ms <= 0.0 || limit_ms > 1000.0 {
            bail!("thresholds must be in (0, 1000] ms");
        }
        if a_ms >= b_ms {
            bail!("threshold A ({a_ms} ms) must be below B ({b_ms} ms)");
        }
        if b_ms >= limit_ms {
            bail!("threshold B ({b_ms} ms) must be below the limit ({limit_ms} ms)");
        }
        self.a_ms.store(a_ms.to_bits(), Ordering::Relaxed);
        self.b_ms.store(b_ms.to_bits(), Ordering::Relaxed);
        self.limit_ms.store(limit_ms.to_bits(), Ordering::Relaxed);
        Ok(())
    }

    pub fn a_ms(&self) -> f32 {
        f32::from_bits(self.a_ms.load(Ordering::Relaxed))
    }
    pub fn b_ms(&self) -> f32 {
        f32::from_bits(self.b_ms.load(Ordering::Relaxed))
    }

    pub fn limit_ms(&self) -> f32 {
        f32::from_bits(self.limit_ms.load(Ordering::Relaxed))
    }

    pub fn snapshot(&self) -> ProbeThresholdsSnapshot {
        ProbeThresholdsSnapshot {
            a_ms: self.a_ms(),
            b_ms: self.b_ms(),
            limit_ms: self.limit_ms(),
        }
    }

    pub fn band(&self, predicted_ms: f32) -> Band {
        Band::classify(predicted_ms, self.a_ms(), self.b_ms(), self.limit_ms())
    }

    /// Restore from the session sidecar (validated through `set`; a
    /// hand-edited file can't smuggle a wrong order in).
    pub fn restore(&self, snap: &ProbeThresholdsSnapshot) {
        if let Err(e) = self.set(snap.a_ms, snap.b_ms, snap.limit_ms) {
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
    /// Read back a JPEG for the verdict (a blocking readback; the background
    /// warm-up has no reader for it, so it skips the cost).
    pub thumbnail: bool,
}

struct ProbeItem {
    key: String,
    cache_key: String,
    label: String,
    calibration: bool,
    thumbnail: bool,
    frames_total: u32,
    frames_done: u32,
    /// Draws per measured frame — grown during warmup, then fixed.
    draws: u32,
    samples: Vec<f32>,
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
    thumbnail_b64: Option<String>,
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
            let pair = crate::memory::Memory::new(gpu, (probe_w.div_ceil(div), probe_h.div_ceil(div)), &spec.label);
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
            frames_done: 0,
            draws: 1,
            samples: Vec::with_capacity(PROBE_FRAMES as usize),
            bind_group,
            memory,
            slots,
            prepare: has_prepare.then_some(ProbePrepare { tile_px: PREPARE_FIRST_PX, best_ns: None, samples: 0 }),
            _layer_buffer: layer_buffer,
            p95_ms: None,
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

    /// Run probe frames until the per-iteration budget is spent. Returns
    /// true once every item has finished (call `finalize` then). `timer`
    /// (perf PM2) puts timestamps on the probe passes for `perf.gpu.probe`.
    pub fn step(
        &mut self,
        gpu: &GpuContext,
        mut timer: Option<&mut crate::gpu_timing::GpuTimer>,
        budget: Duration,
    ) -> bool {
        let slice_start = Instant::now();
        while slice_start.elapsed() < budget {
            let Some(item) = self.items.get_mut(self.current) else {
                return true;
            };
            if item.frames_done >= item.frames_total {
                if item.p95_ms.is_none() {
                    item.p95_ms = Some(p95(&item.samples));
                    if item.calibration {
                        self.floor_ms = item.p95_ms.unwrap_or(self.floor_ms);
                    }
                    if item.thumbnail {
                        // The pipeline blends additively, so a batched frame is
                        // `draws`× too bright: re-render one draw for the picture.
                        if item.draws > 1 {
                            if let Some(pipeline) = gpu.pipeline_cache.get(&item.cache_key) {
                                draw_frame(gpu, &self.target_view, pipeline, &item.bind_group, item.memory.as_ref(), item.slots.as_ref(), 1, None);
                            }
                        }
                        item.thumbnail_b64 = read_thumbnail(
                            gpu,
                            &self.target_texture,
                            self.probe_w,
                            self.probe_h,
                        );
                    }
                }
                // shader-memory P2: then its bake, one timed tile per iteration.
                let pipeline = gpu.pipeline_cache.get(&item.cache_key).and_then(|p| p.prepare.as_ref());
                match (item.prepare.as_mut().filter(|p| p.samples < PREPARE_SAMPLES), pipeline) {
                    (Some(prep), Some(pipeline)) => {
                        let rows = ((prep.tile_px / self.probe_w as u64) as u32).clamp(1, self.probe_h);
                        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
                        let t0 = Instant::now();
                        // GPU time where the adapter has timestamps (no floor to take off).
                        let (ms, floor) = match draw_prepare(gpu, &self.target_view, pipeline, &item.bind_group, [self.probe_w, rows]) {
                            Some(gpu_ms) => (gpu_ms, 0.0),
                            None => (t0.elapsed().as_secs_f64() * 1000.0, self.floor_ms as f64),
                        };
                        if ms < floor + PREPARE_READABLE_MS && rows < self.probe_h {
                            // Too small to read above the frame's fixed floor: four times the pixels.
                            prep.tile_px *= 4;
                        } else {
                            let ns = (ms - floor).max(0.0) * 1e6 / (rows as f64 * self.probe_w as f64);
                            prep.best_ns = Some(prep.best_ns.map_or(ns, |b| b.min(ns)));
                            prep.samples += 1;
                        }
                    }
                    _ => self.current += 1,
                }
                continue;
            }
            let Some(pipeline) = gpu.pipeline_cache.get(&item.cache_key) else {
                // Should be unreachable (the caller compiled before probing);
                // treat as a zero-cost item rather than wedging the session.
                log::warn!("probe: pipeline {} vanished from cache — skipping", item.cache_key);
                item.frames_done = item.frames_total;
                continue;
            };

            // One measured probe frame: write the (animated) pessimistic
            // frame state, drain whatever the live leg left on the queue (or
            // its cost lands in this sample), render, then block until the
            // GPU drains. The blocking wait is the measurement — it's
            // bounded by the very frame cost we're probing, and `step`
            // yields between frames.
            gpu.queue.write_buffer(
                &self.frame_buf,
                0,
                bytemuck::bytes_of(&pessimistic_frame_state(
                    item.frames_done,
                    self.probe_w,
                    self.probe_h,
                )),
            );
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let t0 = Instant::now();
            let writes = timer
                .as_deref_mut()
                .and_then(|t| t.writes(crate::perf::GpuPass::Probe));
            draw_frame(gpu, &self.target_view, pipeline, &item.bind_group, item.memory.as_ref(), item.slots.as_ref(), item.draws, writes);
            let elapsed = t0.elapsed();
            if item.frames_done >= PROBE_WARMUP {
                item.samples.push(elapsed.as_secs_f32() * 1000.0);
            } else if !item.calibration
                && item.draws < MAX_DRAWS
                && elapsed.as_secs_f32() * 1000.0 < self.floor_ms + BATCH_TARGET.as_secs_f32() * 1000.0
            {
                item.draws *= 2;
            }
            item.frames_done += 1;
        }
        self.current >= self.items.len()
    }

    /// Compute verdicts. `stored_overhead_ms` is the caller's remembered
    /// calibration floor; a calibration item in this session supersedes it.
    pub fn finalize(self, stored_overhead_ms: Option<f32>, thresholds: &ProbeThresholds) -> SessionResult {
        let measured_overhead_ms = self
            .items
            .iter()
            .find(|i| i.calibration)
            .and_then(|i| i.p95_ms);
        let overhead = measured_overhead_ms.or(stored_overhead_ms).unwrap_or(0.0);

        let mut verdicts = Vec::new();
        let mut worst_band = Band::Green;
        let mut worst_predicted = 0.0f32;
        for item in self.items.into_iter().filter(|i| !i.calibration) {
            let measured = item.p95_ms.unwrap_or(0.0);
            let predicted = predict(overhead, measured, item.draws, self.ratio);
            let band = thresholds.band(predicted);
            worst_band = worst_band.max(band);
            worst_predicted = worst_predicted.max(predicted);
            log::info!(
                "probe [{}]: measured p95 {:.2} ms for {} draw(s) @ half res → predicted {:.2} ms full res ({})",
                item.label,
                measured,
                item.draws,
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
        }
    }
}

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
        // Every surface read takes its tapping branch: all maps, both photos, depth.
        depth_bound: 1.0,
        dt: 1.0 / 60.0,
        resolution: [w as f32, h as f32, 0.0, 0.0],
        surface_flags: [u32::MAX, 1, 1, 0],
        wall: [0.18, 2.5, 1.0, 0.0],
    }
}

/// Pessimistic scalar for a probed param: descriptor `max` when declared,
/// otherwise the current value evaluated with audio pinned to 1.0.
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

/// shader-memory P2: a `prepare` is priced on growing tiles from this many pixels (at
/// half resolution), ×4 until a tile reads [`PREPARE_READABLE_MS`] of GPU time (wall
/// clock above the frame's floor without timestamp queries) or covers the probe canvas,
/// then the best of [`PREPARE_SAMPLES`] tiles.
/// Even a refused-heavy bake costs the live output a few ms per probe step.
const PREPARE_FIRST_PX: u64 = 256;
const PREPARE_READABLE_MS: f64 = 1.0;
const PREPARE_SAMPLES: u32 = 3;

/// A probed item's `fn prepare`: the tile size it reached and the best cost per pixel.
struct ProbePrepare {
    tile_px: u64,
    best_ns: Option<f64>,
    samples: u32,
}

/// One timed tile of a bake: `[w, rows]` from the top of the probe target.
fn draw_prepare(
    gpu: &GpuContext,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    [w, rows]: [u32; 2],
) -> Option<f64> {
    crate::prepare::timed_pass_blocking(gpu, "probe prepare encoder", |encoder, timestamp_writes| {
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
            timestamp_writes,
        });
        pass.set_pipeline(pipeline);
        pass.set_scissor_rect(0, 0, w, rows);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    })
}

/// Submit one probe frame of `draws` fullscreen draws (cleared first).
/// A probe item's memory: the texture pair and, per texture, the bind group that
/// reads the *other* one (what an update renders through).
struct ProbeMemory {
    pair: crate::memory::Memory,
    reads: [wgpu::BindGroup; 2],
    /// Updates per draw (K13's steps).
    steps: u32,
}

#[allow(clippy::too_many_arguments)]
fn draw_frame(
    gpu: &GpuContext,
    target: &wgpu::TextureView,
    pipeline: &crate::gpu::EffectPipeline,
    bind_group: &wgpu::BindGroup,
    memory: Option<&ProbeMemory>,
    slots: Option<&crate::memory::Slots>,
    draws: u32,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("probe frame encoder"),
        });
    // K12: one tick per draw, before the updates, as a frame runs it.
    if let (Some(slots), Some(tick)) = (slots, pipeline.tick.as_ref()) {
        for _ in 0..draws {
            // The bind group reads texture 0; cost, not content, is the point.
            slots.encode_tick(&mut encoder, 1, tick, bind_group, None);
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
    {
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
    gpu.queue.submit(std::iter::once(encoder.finish()));
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
}

fn p95(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut v = samples.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((v.len() as f32) * 0.95).clamp(0.0, (v.len() - 1) as f32) as usize;
    v[idx]
}

/// Blocking readback of the probe target's last frame → 160-px JPEG. Runs
/// once per probed pipeline at session end; the wait is a handful of ms on
/// a texture this small.
fn read_thumbnail(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    w: u32,
    h: u32,
) -> Option<String> {
    let (jpeg, _, _) = read_jpeg(gpu, texture, [0, 0, w, h], 160)?;
    use base64::Engine;
    Some(base64::engine::general_purpose::STANDARD.encode(jpeg))
}

/// Blocking readback of `rect` (`[x, y, w, h]`) of a composite-format
/// texture → a JPEG at most `target_w` wide. Returns the bytes and size.
pub(crate) fn read_jpeg(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    rect: [u32; 4],
    target_w: u32,
) -> Option<(Vec<u8>, u32, u32)> {
    let [x, y, w, h] = rect;
    let bytes_per_row = ((w * 8 + 255) / 256) * 256;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe thumbnail readback"),
        size: (bytes_per_row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("probe thumbnail encoder"),
        });
    enc.copy_texture_to_buffer(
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
    gpu.queue.submit(std::iter::once(enc.finish()));
    let (tx, rx) = crossbeam_channel::bounded(1);
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res.is_ok());
    });
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    if !rx.try_recv().unwrap_or(false) {
        return None;
    }
    let jpeg = {
        let data = buffer.slice(..).get_mapped_range().expect("buffer is mapped");
        crate::telemetry::encode_jpeg_thumbnail(&data, w, h, bytes_per_row, target_w).ok()
    };
    buffer.unmap();
    jpeg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::SliderBank;

    #[test]
    fn thresholds_validate_and_clamp() {
        let t = ProbeThresholds::new();
        assert_eq!(t.a_ms(), 3.0);
        assert_eq!(t.b_ms(), 8.0);
        assert_eq!(t.limit_ms(), 33.3);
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
        assert_eq!(p95(&v), 96.0);
        assert_eq!(p95(&[]), 0.0);
    }
}
