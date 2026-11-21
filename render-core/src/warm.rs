//! Preparing effect pipelines without stalling the output.
//!
//! wgpu's Metal backend holds one device-wide lock while it compiles a shader,
//! and the render thread takes that lock every frame (`queue.write_buffer`
//! allocates a staging buffer), so even a compile on another thread freezes
//! the projector when it uses the render device. [`Precompiler`] compiles on a
//! **shadow device** instead: a second `wgpu::Instance` has its own lock, and
//! the OS shader cache it fills makes the later compile on the real device
//! take about 0.5 ms (measured 2026-10-31: 25–29 ms cold on the shadow with
//! a 0.1–0.4 ms worst `write_buffer`, against 11–63 ms stalls for a cold
//! compile on the real device from another thread). Same source, same layout
//! and same formats are what make the cache hit. A driver without such a cache
//! just compiles again on the real device, which is the cost it always had.
//!
//! [`VerdictStore`] remembers the probe's prediction per pipeline in
//! `<scene_dir>/.wzrd/probe_verdicts.json`, so the ~1 s probe runs once per
//! shader, not once per click.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use crossbeam_channel::{unbounded, Receiver, Sender};
use serde::{Deserialize, Serialize};

use crate::gpu::{build_effect_pipeline, compose_shader, create_layer_bind_group_layout, EffectSource};

struct Job {
    key: String,
    wgsl: Arc<EffectSource>,
}

/// A finished background compile. `error` means the shader is bad and would
/// fail (or panic the device) on the real one too.
pub struct Compiled {
    pub key: String,
    pub error: Option<String>,
}

/// The background compile thread. It holds no real-device state and exits when
/// this handle drops, finishing at most the shader it is on.
pub struct Precompiler {
    jobs: Sender<Job>,
    done_tx: Sender<Compiled>,
    done: Receiver<Compiled>,
}

impl Precompiler {
    pub fn spawn() -> Self {
        let (jobs, job_rx) = unbounded::<Job>();
        let (done_tx, done) = unbounded();
        let worker_done = done_tx.clone();
        let spawned = thread::Builder::new()
            .name("shader-precompile".into())
            .spawn(move || run(job_rx, worker_done));
        if let Err(e) = spawned {
            log::warn!("shader precompile thread failed to start: {e}");
        }
        Self { jobs, done_tx, done }
    }

    /// Compile `wgsl` on the shadow device. It shares the body's one parse
    /// (shader-memory P0): parsed here first if nobody needed it yet.
    pub fn submit(&self, key: &str, wgsl: &Arc<EffectSource>) {
        let job = Job { key: key.to_string(), wgsl: Arc::clone(wgsl) };
        if self.jobs.send(job).is_err() {
            // No worker: report it done so the caller compiles on the real
            // device (the old cost) rather than waiting forever.
            let _ = self.done_tx.send(Compiled { key: key.to_string(), error: None });
        }
    }

    pub fn poll(&self) -> Vec<Compiled> {
        self.done.try_iter().collect()
    }
}

struct ShadowDevice {
    // Held so the adapter's lock and shader cache outlive the device.
    _instance: wgpu::Instance,
    device: wgpu::Device,
    _queue: wgpu::Queue,
    layout: wgpu::PipelineLayout,
}

impl ShadowDevice {
    fn new() -> Option<Self> {
        let instance = crate::gpu::new_instance();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("shader precompile device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
                ..Default::default()
            },
        ))
        .map_err(|e| log::warn!("shader precompile device failed: {e}"))
        .ok()?;
        let bind_group_layout = create_layer_bind_group_layout(&device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layer pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        Some(Self { _instance: instance, device, _queue: queue, layout })
    }

    fn compile(&self, job: &Job) -> Option<String> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let built = build_effect_pipeline(&self.device, &self.layout, &job.key, &job.wgsl);
        let scoped = pollster::block_on(scope.pop());
        let _ = self.device.poll(wgpu::PollType::Poll);
        match (built, scoped) {
            (Err(e), _) => Some(format!("{e:#}")),
            (Ok(_), Some(e)) => Some(format!("shader rejected: {e}")),
            (Ok(_), None) => None,
        }
    }
}

fn run(jobs: Receiver<Job>, done: Sender<Compiled>) {
    let shadow = ShadowDevice::new();
    if shadow.is_none() {
        log::warn!("no shader precompile device: new effects compile on the render thread");
    }
    for job in jobs {
        let error = shadow.as_ref().and_then(|s| s.compile(&job));
        if done.send(Compiled { key: job.key, error }).is_err() {
            return;
        }
    }
}

/// 4 (2026-11-08): verdicts became GPU time (timestamps) instead of wall clock,
/// ~3× lower; every older file is stale.
const VERDICTS_VERSION: u32 = 4;

#[derive(Serialize, Deserialize)]
struct VerdictFile {
    version: u32,
    /// Predictions only hold for this GPU, canvas, probe clock and engine
    /// shader wrapper (its code: comments and layout don't count).
    stamp: String,
    floor_ms: f32,
    cost_ms: HashMap<String, f32>,
}

/// What the probe learned, per pipeline key. Bands aren't stored, so an
/// operator threshold change applies to old verdicts. The caller only records
/// verdicts that passed: a refusal may have been a noisy measurement and is
/// re-measured.
///
/// **The floor is stored apart from each shader's cost, as the lowest ever
/// seen.** The floor is wall-clock scheduling time, so it swings with machine
/// load (1.4 ms quiet, 8.4 ms during a cargo build), while a shader's cost is
/// measured against a floor taken moments earlier. Storing `floor + cost` per
/// shader made one busy minute flag every effect as heavy for good.
pub struct VerdictStore {
    path: PathBuf,
    stamp: String,
    floor_ms: f32,
    cost_ms: HashMap<String, f32>,
}

impl VerdictStore {
    /// `clock`: what the probe times with (`"gpu"` timestamps or `"wall"`); the
    /// two read about 3× apart, so one's verdicts never stand for the other's.
    pub fn open(scene_dir: &std::path::Path, adapter: &str, width: u32, height: u32, clock: &str) -> Self {
        let path = scene_dir.join(".wzrd").join("probe_verdicts.json");
        // Everything a compiled effect is made of besides its own body: the prelude
        // and entries, and the modules a body may `#import`.
        let engine_wgsl: String = std::iter::once(compose_shader("")).chain(crate::gpu::lib_sources().map(String::from)).collect();
        let stamp = format!("{adapter}|{width}x{height}|{clock}|{:016x}", fnv1a(&wgsl_code(&engine_wgsl)));
        let saved = std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<VerdictFile>(&raw).ok())
            .filter(|f| f.version == VERDICTS_VERSION && f.stamp == stamp);
        let (floor_ms, cost_ms) = saved.map_or((f32::MAX, HashMap::new()), |f| (f.floor_ms, f.cost_ms));
        Self { path, stamp, floor_ms, cost_ms }
    }

    /// Predicted full-res p95 for a pipeline.
    pub fn predicted_ms(&self, key: &str) -> Option<f32> {
        self.cost_ms.get(key).map(|cost| self.floor_ms + cost)
    }

    /// Record a batch measured against `floor_ms` and rewrite the file (small;
    /// atomic temp + rename).
    pub fn record(&mut self, floor_ms: f32, costs: impl IntoIterator<Item = (String, f32)>) {
        self.floor_ms = self.floor_ms.min(floor_ms);
        self.cost_ms.extend(costs);
        let file = VerdictFile {
            version: VERDICTS_VERSION,
            stamp: self.stamp.clone(),
            floor_ms: self.floor_ms,
            cost_ms: self.cost_ms.clone(),
        };
        if let Err(e) = write_atomic(&self.path, &file) {
            log::warn!("could not save probe verdicts: {e:#}");
        }
    }
}

fn write_atomic(path: &std::path::Path, file: &VerdictFile) -> anyhow::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(file)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// WGSL with its comments and layout stripped: what the shader runs, so a
/// prelude comment or reflow keeps every saved verdict. (Any code change still
/// clears them, cost-relevant or not — telling the two apart isn't cheap.)
fn wgsl_code(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut depth = 0u32;
    let mut rest = src;
    while !rest.is_empty() {
        if depth == 0 && rest.starts_with("//") {
            rest = rest.find('\n').map_or("", |i| &rest[i..]);
        } else if rest.starts_with("/*") {
            depth += 1;
            rest = &rest[2..];
        } else if depth > 0 && rest.starts_with("*/") {
            depth -= 1;
            rest = &rest[2..];
        } else {
            let c = rest.chars().next().expect("non-empty");
            if depth == 0 {
                if c.is_whitespace() {
                    if !out.ends_with(' ') {
                        out.push(' ');
                    }
                } else {
                    out.push(c);
                }
            }
            rest = &rest[c.len_utf8()..];
        }
    }
    out.trim().to_string()
}

fn fnv1a(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prediction only holds for the GPU and canvas it was measured on;
    /// reusing it elsewhere would let a too-heavy shader skip the probe.
    #[test]
    fn verdicts_survive_a_reopen_but_not_a_different_gpu_or_canvas() {
        let dir = std::env::temp_dir().join(format!("wzrd-verdicts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = VerdictStore::open(&dir, "gpu-a", 1920, 1080, "gpu");
        store.record(1.5, [("file:x#1".to_string(), 2.0)]);

        assert_eq!(VerdictStore::open(&dir, "gpu-a", 1920, 1080, "gpu").predicted_ms("file:x#1"), Some(3.5));
        assert_eq!(VerdictStore::open(&dir, "gpu-b", 1920, 1080, "gpu").predicted_ms("file:x#1"), None);
        assert_eq!(VerdictStore::open(&dir, "gpu-a", 1280, 720, "gpu").predicted_ms("file:x#1"), None);
        // Wall-clock verdicts read ~3× GPU time: never mixed.
        assert_eq!(VerdictStore::open(&dir, "gpu-a", 1920, 1080, "wall").predicted_ms("file:x#1"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One effect tested while the machine was busy must not raise every other
    /// effect's prediction past the "heavy" threshold.
    #[test]
    fn a_floor_measured_under_load_does_not_inflate_saved_predictions() {
        let dir = std::env::temp_dir().join(format!("wzrd-floor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = VerdictStore::open(&dir, "gpu", 1920, 1080, "gpu");
        store.record(1.5, [("a".to_string(), 0.5)]);
        store.record(8.4, [("b".to_string(), 0.5)]);

        assert_eq!(store.predicted_ms("a"), Some(2.0));
        assert_eq!(store.predicted_ms("b"), Some(2.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A comment or reflow in the engine's wrapper keeps the saved verdicts; code doesn't.
    #[test]
    fn the_stamp_ignores_comments_and_layout() {
        let a = "fn f() -> f32 {\n    // cost: none\n    return 1.0; /* nested /* c */ */\n}\n";
        let b = "fn f() -> f32 { return 1.0; }";
        assert_eq!(wgsl_code(a), wgsl_code(b));
        assert_ne!(wgsl_code(b), wgsl_code("fn f() -> f32 { return 2.0; }"));
    }
}
