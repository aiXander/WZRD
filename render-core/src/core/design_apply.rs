//! §5.6 design applies: every edit that enters the design leg (`scene.load`,
//! watcher reloads, effect upserts, the autosave restore) is analysed for
//! pipelines the cache hasn't cleared, compiled off the render thread
//! (`warm.rs`), pre-flight probed a few ms per frame, then swapped in or
//! refused. Also the background warm-up that prepares the catalog before
//! anyone clicks it (`EffectWarm`).

use super::*;

/// A design-scene apply that is waiting on its probe verdict. Carries the
/// parsed scene + raw JSON forward so the swap happens only after the probe
/// clears, plus the (optional) RPC reply channel to unblock.
pub(super) struct PendingDesignApply {
    pub(super) scene: SceneFile,
    pub(super) raw: String,
    pub(super) target_label: String,
    /// §5.10 — who caused this apply; carried into the change ring and the
    /// hot_reload correlation stamp when the probe resolves.
    pub(super) actor: Actor,
    pub(super) reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
    pub(super) started: Instant,
    pub(super) stage: ApplyStage,
}

/// A pipeline the design leg doesn't have yet (see `analyze_new_pipelines`).
pub(super) struct NewPipeline {
    pub(super) key: String,
    pub(super) wgsl: std::sync::Arc<crate::gpu::EffectSource>,
    pub(super) label: String,
    pub(super) params: LayerParamsGpu,
    /// shader-memory K13: what the probe runs per draw.
    pub(super) memory: crate::effects::MemoryShape,
}

/// Where a design apply stands. No stage blocks the render thread: the compile
/// runs on the shadow device (`warm.rs`), the probe a few ms per frame, the
/// clip and still opens on a worker.
pub(super) enum ApplyStage {
    Compiling {
        new: Vec<NewPipeline>,
        waiting: std::collections::HashSet<String>,
        error: Option<String>,
    },
    Probing(ProbeSession),
    /// Cleared (or had nothing to clear): the images it brings in are opening;
    /// the plan builds when they land. `report` is the probe's verdict, if one ran.
    Opening { opens: ImageOpens, report: Option<ProbeReport> },
}

impl PendingDesignApply {
    /// Would this apply's in-flight work clear all of `keys`?
    fn covers(&self, keys: &[&str]) -> bool {
        keys.iter().all(|k| match &self.stage {
            ApplyStage::Compiling { new, .. } => new.iter().any(|n| n.key == *k),
            ApplyStage::Probing(s) => s.probed().any(|(key, _)| key == *k),
            ApplyStage::Opening { .. } => false,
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
pub(super) struct WarmItem {
    pub(super) key: String,
    pub(super) label: String,
    pub(super) wgsl: std::sync::Arc<crate::gpu::EffectSource>,
    pub(super) params: LayerParamsGpu,
    pub(super) memory: crate::effects::MemoryShape,
}

/// Background warm-up state (`Core::step_warm`), one effect at a time.
#[derive(Default)]
pub(super) struct WarmState {
    pub(super) queue: std::collections::VecDeque<WarmItem>,
    pub(super) compiling: Option<WarmItem>,
    /// Compiled under a holding key, waiting for a test.
    pub(super) untested: std::collections::VecDeque<WarmItem>,
    pub(super) session: Option<ProbeSession>,
}

/// Cache keys for pipelines still under test. A pipeline under its real key
/// means "cleared to enter design", so a test subject must not sit there.
pub(super) const APPLY_HOLD_PREFIX: &str = "probing:";

pub(super) const WARM_HOLD_PREFIX: &str = "warm:";

/// A compile on the real device taking this long means the shadow device's
/// work didn't reach the OS shader cache (it normally takes ~0.5 ms).
pub(super) const COLD_COMPILE_WARN: Duration = Duration::from_millis(5);
impl Core {
    /// §5.6 — apply a scene to the **design** leg, gating any pipelines new
    /// to the cache behind the pre-flight probe (whatever the entry path:
    /// `scene.load`, watcher reloads, the autosave restore). On red the
    /// previous design plan stays; on green/yellow the plan swaps in
    /// ([`Core::finish_design_apply`]).
    pub(super) fn apply_design_scene(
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

    pub(super) fn fail_design_apply(
        &self,
        target_label: &str,
        actor: Actor,
        started: Instant,
        msg: String,
        reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
    ) {
        self.refuse_design_apply(target_label, actor, started, msg, None, reply);
    }

    /// A design apply that ends without a swap: logged, announced on
    /// `hot_reload` (with the probe's verdict when one ran) and replied to.
    pub(super) fn refuse_design_apply(
        &self,
        target_label: &str,
        actor: Actor,
        started: Instant,
        msg: String,
        probe: Option<ProbeReport>,
        reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
    ) {
        log::error!("rejecting design update ({target_label}): {msg}");
        self.emit_hot(
            target_label,
            false,
            started.elapsed().as_secs_f32() * 1000.0,
            Some(msg.clone()),
            probe,
            actor,
        );
        if let Some(r) = reply {
            let _ = r.send(Err(msg));
        }
    }

    pub(super) fn precompiler(&mut self) -> &Precompiler {
        self.precompiler.get_or_insert_with(|| {
            let p = Precompiler::spawn();
            p.submit(PROBE_NULL_KEY, &probe::probe_null_source());
            p
        })
    }

    /// The saved prediction for a pipeline, if it still passes the operator's
    /// thresholds. A failing one is re-measured, never refused from memory.
    pub(super) fn passing_verdict(&self, key: &str) -> Option<f32> {
        let predicted = self.verdicts.as_ref()?.predicted_ms(key)?;
        (self.probe_thresholds.band(predicted) != Band::Red).then_some(predicted)
    }

    /// Saved verdicts for the pipelines `scene` brings into the design leg, so
    /// a yellow shader is still flagged and an agent still hears the number
    /// when no probe ran. No thumbnail: nothing rendered.
    pub(super) fn known_verdict_report(&self, scene: &SceneFile) -> Option<ProbeReport> {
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
    pub(super) fn compile_prepared(&mut self, cache_key: &str, key: &str, wgsl: &crate::gpu::EffectSource) -> Result<()> {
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
    pub(super) fn clear_pipeline(&mut self, cache_key: &str, key: &str) {
        if let Some(gpu) = self.gpu.as_mut() {
            if let Some(pipeline) = gpu.pipeline_cache.remove(cache_key) {
                gpu.pipeline_cache.insert(key.to_string(), pipeline);
            }
        }
    }

    /// Which user pipelines would `scene` need that the cache doesn't hold,
    /// plus a pessimistic probe payload for each.
    pub(super) fn analyze_new_pipelines(&self, scene: &SceneFile) -> Result<Vec<NewPipeline>> {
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
    pub(super) fn pessimistic_params(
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
                InputSlot::Scalar { name, meta, default } => Some((name.as_str(), probe::pinned_dial(meta, *default))),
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
    pub(super) fn drain_precompiler(&mut self) {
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
    pub(super) fn start_design_probe(&mut self, mut pending: PendingDesignApply, new: Vec<NewPipeline>) {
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
    pub(super) fn step_probe(&mut self) {
        self.drain_precompiler();
        let Some(mut pending) = self.pending_apply.take() else {
            self.step_warm();
            return;
        };
        if let ApplyStage::Opening { opens, .. } = &mut pending.stage {
            if !opens.poll() {
                self.pending_apply = Some(pending);
                return;
            }
            let PendingDesignApply { scene, raw, target_label, actor, reply, started, stage } = pending;
            let ApplyStage::Opening { mut opens, report } = stage else { unreachable!("matched above") };
            self.note_open_latency(opens.age());
            self.land_design_apply(scene, raw, &target_label, actor, reply, report, started, opens.take_done());
            return;
        }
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
                    _ => unreachable!("matched above"),
                };
                self.start_design_probe(pending, new);
                return;
            }
            ApplyStage::Probing(session) => session,
            ApplyStage::Opening { .. } => unreachable!("landed above"),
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
            self.refuse_design_apply(&pending.target_label, pending.actor, pending.started, msg, Some(report), pending.reply);
            self.gc_pipelines();
            return;
        }
        if result.worst_band == Band::Red {
            let msg = if result.unmeasured.is_empty() {
                format!(
                    "too heavy to load: predicted {:.1} ms per frame alone, over the {:.1} ms limit",
                    result.worst_predicted_ms,
                    self.probe_thresholds.limit_ms()
                )
            } else {
                format!(
                    "not loaded: the probe could not measure {} (no frame came back), so it can't vouch for it; send it again",
                    result.unmeasured.join(", ")
                )
            };
            self.refuse_design_apply(&pending.target_label, pending.actor, pending.started, msg, Some(report), pending.reply);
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
    pub(super) fn warm_enqueue(&mut self) {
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
    pub(super) fn step_warm(&mut self) {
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
            if result.unmeasured.is_empty() {
                log::warn!("effect prepared but too heavy ({:.1} ms predicted)", result.worst_predicted_ms);
            } else {
                log::warn!("effect prepared but the probe could not measure {}", result.unmeasured.join(", "));
            }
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
    pub(super) fn note_prepare_costs(&self, result: &probe::SessionResult) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        for v in &result.verdicts {
            if let Some(ns) = v.prepare_ns_per_px {
                gpu.bakes.note_cost(&v.key, ns);
            }
        }
    }

    /// Save a passed session's results, each shader's cost apart from the
    /// floor it was measured against (see [`VerdictStore`]).
    pub(super) fn record_verdicts(&mut self, result: &probe::SessionResult) {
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
    pub(super) fn warm_compiled(&mut self, item: WarmItem, error: Option<String>) {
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

    /// Swap a probe-cleared (or pipeline-neutral) scene into the design leg.
    /// The images its build brings in (a cue's clip, a still) open off the render
    /// thread first, as an [`ApplyStage::Opening`] apply (latest wins, like any
    /// other); design keeps its plan until they land. Nothing to open: it lands now.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_design_apply(
        &mut self,
        scene: SceneFile,
        raw: String,
        target_label: &str,
        actor: Actor,
        reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
        probe_report: Option<ProbeReport>,
        started: Instant,
    ) {
        let opens = {
            let Self { gpu, pack, registry, scene_path, design, take, plan: live, open_lead_sec, .. } = self;
            // The carry the build will land with (`land_design_apply`), parking included.
            let design_plan = design.as_ref().and_then(|d| d.plan.as_ref());
            let carry = match (design_plan, legs::candidate(take)) {
                (Some(own), None) if take.is_some() => Carry::Mirror(own),
                (Some(own), _) => Carry::Replace(own),
                (None, Some(parked)) => Carry::Mirror(parked),
                (None, None) => live.as_ref().map_or(Carry::Fresh, Carry::Mirror),
            };
            gpu.as_ref().and_then(|gpu| {
                let dir = scene_dir(scene_path);
                let jobs = image_jobs_for(&scene, pack, registry, dir, carry, live.as_ref(), *open_lead_sec);
                ImageOpens::start(gpu, jobs)
            })
        };
        match opens {
            Some(opens) => {
                self.pending_apply = Some(PendingDesignApply {
                    scene,
                    raw,
                    target_label: target_label.to_string(),
                    actor,
                    reply,
                    started,
                    stage: ApplyStage::Opening { opens, report: probe_report },
                });
            }
            None => self.land_design_apply(scene, raw, target_label, actor, reply, probe_report, started, None),
        }
    }

    /// Build + swap into the design leg. Live is untouched by construction.
    /// §5.10: records the mutation in the change ring, mirrors agent-authored
    /// scenes to `.wzrd/scene_agent_latest.json`, and stamps reply + hot_reload
    /// with `{epoch, rev, actor}`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn land_design_apply(
        &mut self,
        scene: SceneFile,
        raw: String,
        target_label: &str,
        actor: Actor,
        reply: Option<crossbeam_channel::Sender<Result<serde_json::Value, String>>>,
        probe_report: Option<ProbeReport>,
        started: Instant,
        opened: Option<Vec<(usize, Result<ImageSource>)>>,
    ) {
        let build = {
            let Self {
                gpu,
                pack,
                registry,
                scene_path,
                design,
                clip_fade,
                take,
                plan: live,
                design_overrides,
                ..
            } = self;
            let gpu = gpu.as_mut().expect("apply_design_scene checked gpu");
            // §5.6 the first draft edit after a TAKE press: the plan design held
            // at the press becomes what the TAKE sends, and design builds beside
            // it on streams and memories of its own (`Mirror`: the two never share).
            let forked = legs::park_candidate(take, design);
            // Same leg: clips the old design plan plays carry straight over
            // — an edit never reopens, blanks or jumps them — and a clip it
            // changes **cuts** (a cue shows at once: "did my fix land?"), unless
            // the layer now plays what the wall plays. That is a fire or an
            // auto-play step mirrored onto the draft, and it fades over the
            // clip-fade master like the wall did, so PREVIEW (the wall + your
            // cues) shows the wall's transition. A TAKE still crossfades over
            // the TAKE fade. With no
            // plan of its own (design's copy of the wall still opening), design
            // copies live's. A clip new to design that the wall plays already
            // starts at the wall's position (`phase`): a fire's draft copy runs in
            // phase with it, so the next TAKE doesn't step the wall back.
            let carry = match (design.as_ref().and_then(|d| d.plan.as_ref()), legs::candidate(take)) {
                (Some(prev), _) => Carry::Replace(prev),
                (None, Some(parked)) => Carry::Mirror(parked),
                (None, None) => live.as_ref().map_or(Carry::Fresh, Carry::Mirror),
            };
            let dir = scene_dir(scene_path);
            let extras = BuildExtras { opened, phase: live.as_ref() };
            let built = PassPlan::build_with(gpu, pack, &scene, registry, dir, carry, extras).map(|mut plan| {
                if let Some(prev) = design.as_mut().and_then(|d| d.plan.as_mut()) {
                    plan.begin_clip_fades(gpu, pack, registry, dir, prev, clip_fade.spec(), live.as_ref(), design_overrides);
                }
                plan
            });
            if built.is_err() && forked {
                legs::unpark_candidate(take, design);
            }
            built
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
                // A copy of live still opening would land an older scene on top.
                self.design_mirror = None;
                design.raw = raw.clone();
                design.autosave_dirty_at = Some(Instant::now());
                // The design leg's clock follows the design scene's tempo
                // (§5.6 full-control-switch: live tempo is untouched until
                // promote).
                self.design_transport
                    .set_bpm(design.scene.transport.bpm, self.clip_fade.seconds());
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
                if actor == Actor::Agent && self.persist {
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
                self.gc_pipelines();
                self.refuse_design_apply(target_label, actor, started, format!("{e:#}"), probe_report, reply);
            }
        }
    }
}
