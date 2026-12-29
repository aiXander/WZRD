//! §5.6 two legs: promote (TAKE) and pull, the live-only verbs (`live.setParam`,
//! `live.load`), the per-leg runtime verbs (`layer.clearMemory`,
//! `clip.transport`, `transport.set`), the preview source toggle and the `deck`
//! channel. Every one runs on the render thread, from `rpc::handle`.

use super::*;
use crate::drivers::MastersSnapshot;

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

/// §5.6 what a TAKE sends is what design held at the press: only that can reach
/// the wall, nothing done during the wait for the bar line or the fade. Design
/// itself stays fully editable meanwhile. Taken by `promote`, dropped when the
/// TAKE lands or a PULL cancels it.
///
/// The press copies only the controls. The plan is design's own until the first
/// draft edit after the press (`land_design_apply`), which parks it here as
/// `candidate` and gives design a new plan beside it: so a TAKE with no edit in
/// its wait costs nothing extra, and one with an edit costs only that edit's
/// own build. While the fade runs, the design composite shows the candidate
/// ([`design_slot`]) under the press's controls.
pub(super) struct TakeSnapshot {
    /// Design's controls at the press: what the fade renders and live adopts.
    pub(super) design: LegControls,
    /// Live's at the press: a live control that differs at the landing was
    /// played on the wall during the wait, and keeps its value.
    live: LegControls,
    /// Design's plan, scene and raw JSON at the press, once a draft edit has
    /// moved design on.
    pub(super) candidate: Option<Candidate>,
}

pub(super) struct Candidate {
    pub(super) plan: PassPlan,
    scene: SceneFile,
    raw: String,
}

/// The first draft edit after a TAKE press: park design's plan as the TAKE's
/// candidate (design is then without one until the edit's build lands). True
/// when it parked one now.
pub(super) fn park_candidate(take: &mut Option<TakeSnapshot>, design: &mut Option<DesignLeg>) -> bool {
    let (Some(t), Some(d)) = (take.as_mut(), design.as_mut()) else { return false };
    if t.candidate.is_some() {
        return false;
    }
    let Some(plan) = d.plan.take() else { return false };
    t.candidate = Some(Candidate { plan, scene: d.scene.clone(), raw: d.raw.clone() });
    true
}

/// The edit that parked the candidate failed to build: design gets its plan back.
pub(super) fn unpark_candidate(take: &mut Option<TakeSnapshot>, design: &mut Option<DesignLeg>) {
    if let (Some(d), Some(c)) = (design.as_mut(), take.as_mut().and_then(|t| t.candidate.take())) {
        d.plan = Some(c.plan);
    }
}

pub(super) fn candidate(take: &Option<TakeSnapshot>) -> Option<&PassPlan> {
    take.as_ref().and_then(|t| t.candidate.as_ref()).map(|c| &c.plan)
}

/// The plan the design composite shows this frame: while a TAKE fades in, what
/// it sends (the parked candidate, else design's own plan, unedited since the
/// press); otherwise design's own.
pub(super) fn design_slot<'a>(
    promote: &PromotePhase,
    take: &'a mut Option<TakeSnapshot>,
    design: &'a mut Option<DesignLeg>,
) -> Option<&'a mut PassPlan> {
    let fading = matches!(promote, PromotePhase::Ramping { .. });
    match take.as_mut().and_then(|t| t.candidate.as_mut()) {
        Some(c) if fading => Some(&mut c.plan),
        _ => design.as_mut().and_then(|d| d.plan.as_mut()),
    }
}

type Reply = crossbeam_channel::Sender<Result<serde_json::Value, String>>;

/// The open-latency estimate before any open has landed: two frames at 60 Hz.
pub(super) const OPEN_LEAD_START_SEC: f64 = 2.0 / 60.0;

/// A wall override that lands with a `live.load`: (layer, param, value; `None` clears).
pub type LoadPin = (String, String, Option<f32>);

/// A `live.load` whose new clips are opening off the render thread. The wall
/// plays the plan it has until they're open; then the build lands in
/// `poll_inbound` (before acquire) and the reply goes out.
pub(super) struct PendingLiveLoad {
    scene: SceneFile,
    raw: String,
    pins: Vec<LoadPin>,
    opens: ImageOpens,
    reply: Reply,
}

/// Design's plan rebuilt as a copy of live (an unedited TAKE, a pull) on streams
/// of its own (the legs never share one), opened off the render thread and built
/// in `poll_inbound` once they're open and the copy is due.
pub(super) struct DesignMirror {
    /// `None`: nothing to open (or no thread): the build opens in line.
    opens: Option<ImageOpens>,
    /// The copy may build: a pull's at once; a TAKE's once it lands (its opens
    /// start with the fade, so they're done by then).
    pub(super) due: bool,
}

/// One leg's knobs, masters and pins, copied out of the shared tables.
pub(super) struct LegControls {
    pub(super) sliders: SliderBank,
    pub(super) masters: MastersSnapshot,
    pub(super) overrides: ParamOverrides,
}

impl LegControls {
    fn copy_of(sliders: &SliderBank, masters: &Masters, overrides: &ParamOverrides) -> Self {
        let out = Self { sliders: SliderBank::default(), masters: masters.snapshot(), overrides: ParamOverrides::default() };
        out.sliders.copy_from(sliders);
        out.overrides.copy_from(overrides);
        out
    }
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
        if self.design_mirror.as_ref().is_some_and(|m| m.due) {
            return Err("design leg is preparing: its copy of the wall is still opening its clips — TAKE again in a moment".into());
        }
        if self.design.as_ref().and_then(|d| d.plan.as_ref()).is_none() {
            return Err("design leg has no built plan to promote".into());
        }
        if matches!(self.promote, PromotePhase::Ramping { .. }) {
            return Err("a promote fade is already ramping — wait for it to complete".into());
        }
        // The press fixes what goes. A re-press while one is pending replaces its
        // timing, not its content: during the wait the draft is the candidate.
        if self.take.is_none() {
            self.take = Some(TakeSnapshot {
                design: LegControls::copy_of(&self.design_sliders, &self.design_masters, &self.design_overrides),
                live: LegControls::copy_of(&self.sliders, &self.masters, &self.overrides),
                candidate: None,
            });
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
        self.take = None;
        let raw = self
            .live_scene_state
            .get()
            .ok_or_else(|| "no live scene state".to_string())?;
        if self.gpu.is_none() {
            return Err("engine not ready".into());
        }
        let live_scene = self.scene.clone();
        let design = self
            .design
            .as_mut()
            .ok_or_else(|| "design leg missing".to_string())?;
        design.scene = live_scene;
        design.raw = raw.clone();
        design.autosave_dirty_at = Some(Instant::now());
        self.scene_state.set(raw);
        // Design's own copy of the wall builds once its clips are open
        // (`land_opens`); its old plan plays until then.
        self.start_design_mirror(Leg::Live, self.open_lead_sec, true);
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
        let in_post = doc.get("post").and_then(|p| p.as_array()).is_some_and(|p| p.iter().any(is_it));
        let entry = if in_post {
            doc.get_mut("post").and_then(|p| p.as_array_mut()).and_then(|p| p.iter_mut().find(|e| is_it(e)))
        } else {
            doc.get_mut(key).and_then(|l| l.as_array_mut()).and_then(|l| {
                l.iter_mut().find_map(|b| {
                    if is_it(b) {
                        return Some(b);
                    }
                    b.get_mut("stages")?.as_array_mut()?.iter_mut().find(|s| is_it(s))
                })
            })
        }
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
        let spec_params = spec_params.or_else(|| self.scene.post.iter_mut().find(|p| p.id == layer).map(|p| &mut p.params));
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
    ///
    /// The clips it brings in open off the render thread first (the wall plays
    /// on meanwhile); the plan lands, and the reply goes out, in a later
    /// `poll_inbound`. A newer fire supersedes one still opening.
    ///
    /// `pins` are wall overrides written in the same step as the plan swap (value
    /// `None` clears): an effect the edit adds can arrive bypassed, with no frame
    /// at full strength in between, which a separate `param.set` can't promise.
    pub fn cmd_live_load(&mut self, raw: String, mut pins: Vec<LoadPin>, reply: Reply) {
        let scene = match self.live_load_scene(&raw) {
            Ok(scene) => scene,
            Err(e) => {
                let _ = reply.send(Err(e));
                return;
            }
        };
        if let Some(mut old) = self.pending_live.take() {
            let _ = old.reply.send(Err("superseded by a newer live.load".into()));
            // The newer scene was built on the older one: its pins still hold.
            old.pins.append(&mut pins);
            pins = old.pins;
        }
        let opens = self.gpu.as_ref().and_then(|gpu| {
            let carry = self.plan.as_ref().map_or(Carry::Fresh, Carry::Replace);
            let dir = scene_dir(&self.scene_path);
            let jobs = image_jobs_for(&scene, &self.pack, &self.registry, dir, carry, None, self.open_lead_sec);
            ImageOpens::start(gpu, jobs)
        });
        match opens {
            Some(opens) => self.pending_live = Some(PendingLiveLoad { scene, raw, pins, opens, reply }),
            None => {
                let _ = reply.send(self.land_live_load(scene, raw, pins, None));
            }
        }
    }

    fn live_load_scene(&self, raw: &str) -> Result<SceneFile, String> {
        if !self.two_leg {
            return Err("live.load requires two-deck mode".into());
        }
        if matches!(self.promote, PromotePhase::Ramping { .. }) {
            return Err("a TAKE fade is ramping — wait for it to complete".into());
        }
        let scene = SceneFile::parse(raw).map_err(|e| format!("{e:#}"))?;
        let new = self.analyze_new_pipelines(&scene).map_err(|e| format!("{e:#}"))?;
        if !new.is_empty() {
            let names: Vec<&str> = new.iter().map(|n| n.label.as_str()).collect();
            return Err(format!("needs_probe: {} hasn't been tested yet", names.join(", ")));
        }
        Ok(scene)
    }

    fn land_live_load(
        &mut self,
        scene: SceneFile,
        raw: String,
        pins: Vec<LoadPin>,
        opened: Option<Vec<(usize, Result<ImageSource>)>>,
    ) -> Result<serde_json::Value, String> {
        // A TAKE fade that started while the clips opened owns the wall now.
        if matches!(self.promote, PromotePhase::Ramping { .. }) {
            return Err("a TAKE fade is ramping — wait for it to complete".into());
        }
        let bpm = self.transport.bpm();
        let old = std::mem::replace(&mut self.scene, scene);
        if let Err(e) = self.rebuild_plan_opened(opened) {
            self.scene = old;
            return Err(format!("{e:#}"));
        }
        self.scene.transport.bpm = bpm;
        self.live_scene_state.set(raw);
        if !pins.is_empty() {
            for (layer, param, value) in &pins {
                match value {
                    Some(v) => self.overrides.set(layer, param, *v),
                    None => {
                        self.overrides.clear(layer, param);
                    }
                }
            }
            session::touch(&self.session_dirty);
        }
        Ok(serde_json::json!({ "ok": true, "warnings": self.plan.as_ref().map(|p| p.warnings.clone()).unwrap_or_default() }))
    }

    /// Start design's copy of a plan: `from`'s (design's own at a TAKE's fade, which
    /// is what goes live; live's at a pull). Its clips open now, `lead_sec` of
    /// clock ahead, on the frames they will show when the copy builds.
    pub(super) fn start_design_mirror(&mut self, from: Leg, lead_sec: f64, due: bool) {
        let opens = {
            let Self { gpu, pack, registry, scene_path, design, plan, .. } = self;
            let source = match from {
                Leg::Live => plan.as_ref(),
                Leg::Design => design.as_ref().and_then(|d| d.plan.as_ref()),
            };
            match (gpu.as_ref(), design.as_ref(), source) {
                (Some(gpu), Some(d), Some(src)) => {
                    let dir = scene_dir(scene_path);
                    let jobs = image_jobs_for(&d.scene, pack, registry, dir, Carry::Mirror(src), None, lead_sec);
                    ImageOpens::start(gpu, jobs)
                }
                _ => None,
            }
        };
        self.design_mirror = Some(DesignMirror { opens, due });
    }

    /// Fold one landing's open latency into the lead the next opens aim by
    /// (bounded: a stalled disk mustn't throw the next fire's frames far ahead).
    pub(super) fn note_open_latency(&mut self, age: Duration) {
        let sec = age.as_secs_f64().min(0.25);
        self.open_lead_sec = 0.7 * self.open_lead_sec + 0.3 * sec;
    }

    /// Land what finished opening off the render thread: a fire (then its
    /// reply), and design's copy of live. Runs in `poll_inbound`, before acquire.
    pub(super) fn land_opens(&mut self) {
        if self.pending_live.as_mut().is_some_and(|p| p.opens.poll()) {
            let PendingLiveLoad { scene, raw, pins, mut opens, reply } = self.pending_live.take().expect("checked");
            self.note_open_latency(opens.age());
            let _ = reply.send(self.land_live_load(scene, raw, pins, opens.take_done()));
        }
        let ready = self
            .design_mirror
            .as_mut()
            .is_some_and(|m| m.due && m.opens.as_mut().is_none_or(ImageOpens::poll));
        if !ready {
            return;
        }
        let opened = self.design_mirror.take().and_then(|m| m.opens).and_then(|mut o| o.take_done());
        let rebuilt = {
            let Self { gpu, pack, registry, design, scene_path, plan: live, .. } = self;
            let carry = live.as_ref().map_or(Carry::Fresh, Carry::Mirror);
            match (gpu.as_mut(), design.as_ref()) {
                (Some(g), Some(d)) => {
                    let extras = BuildExtras { opened, phase: None };
                    PassPlan::build_with(g, pack, &d.scene, registry, scene_dir(scene_path), carry, extras)
                        .map_err(|e| log::error!("design rebuild as a copy of live failed: {e:#}"))
                        .ok()
                }
                _ => None,
            }
        };
        if let (Some(d), Some(plan)) = (self.design.as_mut(), rebuilt) {
            d.plan = Some(plan);
        }
        self.gc_pipelines();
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

    /// `transport.set {bpm?, beat_ago_ms?, resync?, leg?}` — live tempo + downbeat, all
    /// eased over the clip-fade time or [`Glide::BEATS`](crate::drivers::Glide), so nothing on
    /// the wall jumps. `beat_ago_ms` (a tap): the nearest beat was that long ago;
    /// `resync` puts a bar line at "now". `leg: None` hits both legs (the default — one room, one tempo),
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
        beat_ago_ms: Option<f64>,
        resync: bool,
        sync: bool,
        leg: Option<Leg>,
    ) -> Result<serde_json::Value, String> {
        if let Some(b) = bpm {
            if !b.is_finite() || !(20.0..=400.0).contains(&b) {
                return Err(format!("bpm must be within 20..400, got {b}"));
            }
        }
        if let Some(ms) = beat_ago_ms.filter(|ms| !(-1000.0..=10_000.0).contains(ms)) {
            return Err(format!("beat_ago_ms must be within -1000..10000, got {ms}"));
        }
        let ease_sec = self.clip_fade.seconds();
        let live = leg != Some(Leg::Design);
        let design = leg != Some(Leg::Live) && self.two_leg;
        for (on, t) in [(live, &mut self.transport), (design, &mut self.design_transport)] {
            if !on {
                continue;
            }
            match beat_ago_ms {
                Some(ms) => t.tap(bpm.unwrap_or(t.bpm()), ms / 1000.0, ease_sec),
                None => t.set_bpm(bpm.unwrap_or(t.bpm()), ease_sec),
            }
            if resync {
                t.resync(ease_sec);
            }
        }
        if sync && self.two_leg {
            self.design_transport.sync_from(&self.transport);
        }
        let mut reply = self.transport_json();
        reply["ok"] = serde_json::json!(true);
        Ok(reply)
    }

    /// Both legs' clocks (tempo, beats, and the seconds `clock.phase` runs on):
    /// `transport.set`'s reply and the `transport` channel.
    pub(super) fn transport_json(&self) -> serde_json::Value {
        serde_json::json!({
            "live": { "bpm": self.transport.bpm(), "beats": self.transport.beats(), "sec": self.transport.elapsed_sec() },
            "design": { "bpm": self.design_transport.bpm(), "beats": self.design_transport.beats(), "sec": self.design_transport.elapsed_sec() },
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
                    let ready = design_slot(&self.promote, &mut self.take, &mut self.design)
                        .is_none_or(|p| p.clips_ready());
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
                    if let (Some(gpu), Some(live), Some(going)) = (
                        self.gpu.as_ref(),
                        self.plan.as_ref(),
                        design_slot(&self.promote, &mut self.take, &mut self.design),
                    ) {
                        going.seed_memory_from(gpu, live);
                    }
                    // Design's copy of what goes live opens its clips now, on the
                    // frames they'll show when the fade lands, so the landing frame
                    // opens nothing. A draft edit already parked: design keeps its own.
                    if candidate(&self.take).is_none() {
                        let lead = f64::from(fade_ms.max(0.0)) / 1000.0 * f64::from(self.design_masters.speed());
                        self.start_design_mirror(Leg::Design, lead, false);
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

    /// Ramp completion: live adopts the already-built plan the TAKE sends (zero
    /// rebuild, zero hitch on the projector leg — safe because picks are
    /// stateless and pipelines cache-hit). Unedited since the press, that is
    /// design's own, and design then rebuilds a copy from the same scene JSON
    /// ([`DesignMirror`], built in `poll_inbound`); edited, it is the parked
    /// candidate, and design keeps the plan it has. Promote is semantically a **copy**: design keeps
    /// its content, so "promote, push further, promote again" needs no manual
    /// pull between rounds.
    pub(super) fn complete_promote(&mut self) {
        let take = self.take.take();
        let (take, candidate) = match take {
            Some(mut t) => {
                let c = t.candidate.take();
                (Some(t), c)
            }
            None => (None, None),
        };
        let edited = candidate.is_some();
        let going = match candidate {
            Some(c) => Some((c.plan, c.scene, c.raw)),
            None => self
                .design
                .as_mut()
                .and_then(|d| d.plan.take().map(|p| (p, d.scene.clone(), d.raw.clone()))),
        };
        let Some((plan, scene, raw)) = going else {
            log::error!("promote completion with no design plan — aborting");
            self.design_mirror = None;
            self.promote = PromotePhase::Idle;
            self.mix = 0.0;
            self.emit_deck();
            return;
        };
        // Pointer swap: the projector leg adopts the built plan.
        self.plan = Some(plan);
        self.scene = scene;
        self.live_scene_state.set(raw);
        // §5.6 full-control-switch: live adopts design's *entire* control
        // state as it stood at the press — masters (incl. speed), knobs,
        // overrides — plus the design clock itself, so the promoted content
        // continues exactly as it looked in the design preview. A control
        // played on the wall during the wait keeps its value. Design keeps its
        // own copies, with whatever was edited after the press (promote is a
        // copy, not an exchange).
        match &take {
            Some(t) => {
                self.masters.adopt_take(&t.design.masters, &t.live.masters);
                self.sliders.adopt_take(&t.design.sliders, &t.live.sliders);
                self.overrides.adopt_take(&t.design.overrides, &t.live.overrides);
            }
            None => {
                self.masters.copy_from(&self.design_masters);
                self.sliders.copy_from(&self.design_sliders);
                self.overrides.copy_from(&self.design_overrides);
            }
        }
        self.transport.sync_from(&self.design_transport);
        session::touch(&self.session_dirty);
        self.bus.emit_masters(rpc::masters_state(&self.rpc_ctx));
        // Both composites hold identical content at this instant (the fade
        // just finished at mix=1), so snapping mix back to 0 is invisible.
        self.mix = 0.0;
        self.promote = PromotePhase::Idle;

        // Unedited, design's own plan went live: design rebuilds a copy of it on
        // streams of its own, at the playheads live just adopted, so the next TAKE
        // is seamless. Its clips opened during the fade; the build lands in the
        // next `poll_inbound`, before acquire, never inside this wall frame.
        // Edited, design keeps the plan it has.
        if edited {
            self.design_mirror = None;
        } else if let Some(m) = self.design_mirror.as_mut() {
            m.due = true;
        } else {
            self.start_design_mirror(Leg::Live, self.open_lead_sec, true);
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
