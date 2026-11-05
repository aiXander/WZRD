//! §5.6 two legs: promote (TAKE) and pull, the live-only verbs (`live.setParam`,
//! `live.load`), the per-leg runtime verbs (`layer.clearMemory`,
//! `clip.transport`, `transport.set`), the preview source toggle and the `deck`
//! channel. Every one runs on the render thread, from `rpc::handle`.

use super::*;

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
pub(super) enum PromotePhase {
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
pub(super) const PROMOTE_CLIP_GATE: Duration = Duration::from_millis(250);

/// `params[param] = value` on a scene.json layer object.
pub(super) fn set_param(layer: &mut serde_json::Value, param: &str, value: &serde_json::Value) {
    let params = &mut layer["params"];
    if !params.is_object() {
        *params = serde_json::json!({});
    }
    params[param] = value.clone();
}
impl Core {
    /// Current **live** transport bar time (4 beats/bar, matching
    /// `FrameContext`) — promote quantizes to the crowd's musical time.
    pub(super) fn bar_time(&self) -> f32 {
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
        self.bus.emit_masters(rpc::masters_state(&self.rpc_ctx));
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

    /// One leg's plan, for the runtime-only verbs that act on what a leg plays.
    pub(super) fn leg_plan_mut(&mut self, leg: Leg) -> Result<&mut PassPlan, String> {
        match leg {
            Leg::Design => self
                .design
                .as_mut()
                .ok_or("no design leg on a single-leg (headless) run")?
                .plan
                .as_mut(),
            Leg::Live => self.plan.as_mut(),
        }
        .ok_or_else(|| "no plan on that leg".to_string())
    }

    /// `layer.clearMemory` (shader-memory M1c) — the layer's memory on one leg goes to 0
    /// the next frame it draws, and regrows; its slots too (K12). Runtime only: no scene
    /// write, no rev. An error when the layer keeps no memory there.
    pub fn cmd_clear_memory(&mut self, leg: Leg, layer: &str) -> Result<serde_json::Value, String> {
        if !self.leg_plan_mut(leg)?.clear_memory(layer) {
            return Err(format!("layer {layer:?} keeps no memory on that leg (its effect defines neither `fn update` nor `fn tick`)"));
        }
        Ok(serde_json::json!({ "ok": true, "layer": layer, "leg": leg.as_str() }))
    }

    /// `clip.transport` — pause / resume / seek one layer's clip on one leg (a
    /// single-leg run has only live), and report where it is. Runtime only, like a
    /// pin: never written into the scene.
    pub fn cmd_clip_transport(
        &mut self,
        leg: Leg,
        layer: &str,
        pause: Option<bool>,
        seek_sec: Option<f64>,
    ) -> Result<serde_json::Value, String> {
        let t = self
            .leg_plan_mut(leg)?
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
        let mut reply = self.transport_json();
        reply["ok"] = serde_json::json!(true);
        Ok(reply)
    }

    /// Both legs' musical clocks: `transport.set`'s reply and the `transport` channel.
    pub(super) fn transport_json(&self) -> serde_json::Value {
        serde_json::json!({
            "live": { "bpm": self.transport.bpm(), "beats": self.transport.beats() },
            "design": { "bpm": self.design_transport.bpm(), "beats": self.design_transport.beats() },
        })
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
            "source": source.as_str(),
        }))
    }

    /// Advance the promote state machine (once per frame, after the
    /// transport steps). Bar-quantized fades start when the bar index
    /// crosses the armed boundary; ramp completion runs the pointer swap.
    pub(super) fn update_promote(&mut self) {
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
    pub(super) fn complete_promote(&mut self) {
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
        self.bus.emit_masters(rpc::masters_state(&self.rpc_ctx));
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

    pub(super) fn emit_deck(&self) {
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
            preview_source: self.preview_source.as_str().into(),
            two_leg: self.two_leg,
        });
    }
}
