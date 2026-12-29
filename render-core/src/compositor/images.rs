//! A plan's image inputs (C5): clips, stills, stage outputs and feeds; opening them,
//! their playheads, uploads and `clip.energy` follows.

use super::*;

/// What moves a clip's playhead: its leg's transport seconds, and for a beat-synced
/// clip the beats on the same leg.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipClock {
    pub sec: f64,
    pub beats: f64,
    /// Beats per transport second, the tempo.
    pub beats_per_sec: f64,
}

impl ClipClock {
    /// Before the first tick.
    pub(super) const ZERO: Self = Self { sec: 0.0, beats: 0.0, beats_per_sec: 2.0 };

    pub fn of(ctx: &FrameContext) -> Self {
        Self { sec: ctx.elapsed_sec as f64, beats: ctx.beats(), beats_per_sec: ctx.bpm as f64 / 60.0 }
    }

    pub(super) fn later(self, sec: f64) -> Self {
        Self { sec: self.sec + sec, beats: self.beats + sec * self.beats_per_sec, ..self }
    }
}

impl LayerImage {
    /// A picture with no playhead that is always current: a stage's output, or a
    /// feed's target (`feed` = its name).
    pub(super) fn fixed(layer_id: &str, path: PathBuf, source: Arc<Mutex<ImageSource>>, feed: Option<String>) -> Self {
        Self {
            layer_id: layer_id.to_string(),
            path,
            source,
            rate: 1.0,
            beats: None,
            offset_sec: 0.0,
            glide: Glide::default(),
            window: ClipWindow::FULL,
            duration_sec: 0.0,
            step_sec: 0.0,
            current: true,
            seam_mix: 0.0,
            target: None,
            feed,
            paused: None,
            seeking: false,
        }
    }

    /// Clip seconds one beat plays (signed: negative in reverse) when beat-synced.
    fn sec_per_beat(&self) -> Option<f64> {
        let direction = if self.rate == 0.0 { 0.0 } else { self.rate.signum() as f64 };
        self.beats.map(|n| direction * self.window.pass_sec(self.duration_sec) / n)
    }

    /// Clip seconds the clock alone has played: the raw playhead without its offset.
    fn travelled(&self, clock: ClipClock) -> f64 {
        match self.sec_per_beat() {
            Some(k) => clock.beats * k,
            None => clock.sec * self.rate as f64,
        }
    }

    /// Clip seconds per transport second once it is on the beat.
    fn cruise(&self, clock: ClipClock) -> f64 {
        self.sec_per_beat().map_or(self.rate as f64, |k| k * clock.beats_per_sec)
    }

    /// Clip seconds per transport second right now.
    pub(super) fn speed(&self, clock: ClipClock) -> f64 {
        self.cruise(clock) + self.glide.speed(clock.sec)
    }

    /// Play on from raw playhead `raw`, exactly there. A beat-synced clip then eases
    /// its own beats onto the nearest of the grid's, from `speed` (what it ran at
    /// until now; `None` = it starts): nothing it plays is ever skipped or held.
    pub(super) fn play_from(&mut self, raw: f64, speed: Option<f64>, clock: ClipClock) {
        self.offset_sec = raw - self.travelled(clock);
        self.glide = Glide::default();
        if let Some(k) = self.sec_per_beat().filter(|k| *k != 0.0) {
            let span = Glide::BEATS / clock.beats_per_sec;
            // Turned around, it takes the new direction at once.
            let lead = speed.filter(|v| v * k > 0.0).map_or(0.0, |v| v - self.cruise(clock));
            let on_course = self.offset_sec + lead * span / 2.0;
            self.offset_sec = (on_course / k).round() * k;
            self.glide = Glide::new(clock.sec, span, lead, self.offset_sec - on_course);
        }
    }

    /// The beats jumped under a beat-synced clip (a new bar count, a draft snapped to
    /// the wall's clock), `dt` seconds after `last`: it plays on as if they hadn't.
    pub(super) fn ride_over(&mut self, last: ClipClock, dt: f64, clock: ClipClock) {
        if self.beats.is_some() && self.paused.is_none() {
            let speed = self.speed(last);
            self.play_from(self.raw_playhead(last) + speed * dt, Some(speed), clock);
        }
    }

    pub(super) fn raw_playhead(&self, clock: ClipClock) -> f64 {
        self.paused.unwrap_or(self.travelled(clock) + self.offset_sec + self.glide.at(clock.sec))
    }

    pub(super) fn playhead(&self, clock: ClipClock) -> f64 {
        self.window.map(self.raw_playhead(clock), self.duration_sec)
    }

    /// A seamless loop's second picture this tick: its clip time and blend
    /// weight ([`ClipWindow::seam_at`]). `None` without a seam.
    fn seam(&self, clock: ClipClock) -> Option<(f64, f32)> {
        let reverse = self.paused.is_none() && self.rate < 0.0;
        self.window.seam_at(self.raw_playhead(clock), self.duration_sec, reverse)
    }

    /// Does `source` (this image's, locked) show this tick's picture: whether the
    /// playhead frame is up, and the seam's blend weight, `None` while the fade
    /// is on and its frame isn't up (0 between fades and without a seam).
    pub(super) fn shows(&self, source: &ImageSource, clock: ClipClock) -> (bool, Option<f32>) {
        let on = source.is_current(self.playhead(clock), self.step_sec, self.window);
        let seam = match self.seam(clock) {
            Some((head, mix)) if mix > 0.0 => source.seam_shows(head, self.step_sec, self.window).then_some(mix),
            _ => Some(0.0),
        };
        (on, seam)
    }

    /// Ask the decoders for this tick's frames (the playhead's, and a seamless
    /// loop's start) and, with an `encoder`, upload the freshest ready ones;
    /// without one, a fed frame ([`ImageSource::feed`]).
    pub(super) fn advance(&self, encoder: Option<&mut wgpu::CommandEncoder>, clock: ClipClock) {
        let playhead = self.playhead(clock);
        let mut source = self.source();
        let encoder = match encoder {
            Some(enc) => {
                source.encode_upload(enc, playhead, self.window);
                Some(enc)
            }
            None => {
                source.feed(playhead, self.window);
                None
            }
        };
        if let Some((head, _)) = self.seam(clock) {
            source.advance_seam(encoder, head, self.window);
        }
    }

    pub(super) fn source(&self) -> MutexGuard<'_, ImageSource> {
        // A panic mid-upload leaves nothing half-written that matters here.
        self.source.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The same stream at the same playhead, for a [`LayerFade`] to play out.
    pub(super) fn handed_on(&self) -> Self {
        Self {
            layer_id: self.layer_id.clone(),
            path: self.path.clone(),
            source: Arc::clone(&self.source),
            target: None, // what a row plays is the incoming clip
            feed: self.feed.clone(),
            ..*self
        }
    }

    /// Perf-monitor PM1 GPU-MB inventory.
    pub fn gpu_bytes(&self) -> u64 {
        // A feed's target belongs to the feed, whoever reads it.
        if self.feed.is_some() {
            return 0;
        }
        self.source().gpu_bytes()
    }
}

/// What a selector is exactly aimed at, as the deck names it.
pub(super) fn deck_target(select: &crate::scene::SelectorSpec) -> Option<String> {
    if select.canvas {
        return Some(CANVAS_TARGET.to_string());
    }
    match (&select.region, &select.group) {
        (Some(region), _) => Some(region.clone()),
        (None, Some(group)) if select.merge => Some(format!("group:{group}")),
        _ => None,
    }
}

/// Wire each `clip.energy` param to the clip its target plays. A target the
/// pack doesn't have is a mistake worth a warning; one that just isn't playing
/// a clip right now is normal (the operator stopped it).
pub(super) fn plan_follows(passes: &[LayerPass], images: &[LayerImage], pack: &LoadedPack, warnings: &mut Vec<String>) -> Vec<PlanFollow> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for pass in passes {
        // Every region of a layer holds the same driver: one entry per layer.
        if !seen.insert(pass.layer_id.as_str()) {
            continue;
        }
        for follow in pass.scalars.iter().filter_map(ScalarValue::clip_follow) {
            let known = match follow.target.strip_prefix("group:") {
                Some(group) => pack.group_to_slices.contains_key(group),
                None => pack.manifest.regions.iter().any(|r| r.id == follow.target),
            };
            if !known {
                warnings.push(format!(
                    "layer {:?}: clip.energy target {:?} isn't a region or group of this pack, it reads 0",
                    pass.layer_id, follow.target
                ));
            }
            let source = images
                .iter()
                .position(|i| i.target.as_deref() == Some(follow.target.as_str()) && i.source().is_clip())
                .map(|i| (i, crate::clip_envelope::envelope_for(&images[i].path)));
            out.push(PlanFollow { follow: follow.clone(), source });
        }
    }
    out
}

impl PassPlan {
    /// `clip.transport`: pause / resume / seek the clip a layer plays, then read
    /// where it is. Runtime only: the scene keeps no pause. `pause` applies
    /// before `seek_sec` (clip seconds, clamped into the trim), so one call can
    /// park the clip on a frame. A seek holds the old frame up until the new one
    /// decodes. `None` when the layer plays no clip on this plan.
    pub fn clip_transport(&mut self, layer_id: &str, pause: Option<bool>, seek_sec: Option<f64>) -> Option<ClipTransport> {
        let clock = self.clock;
        let mut out = None;
        for img in self.images.iter_mut().filter(|i| i.layer_id == layer_id && i.feed.is_none()) {
            let Some((fps, frames, duration)) = img.source().clip_timing() else { continue };
            match pause {
                Some(true) if img.paused.is_none() => img.paused = Some(img.raw_playhead(clock)),
                Some(false) => {
                    if let Some(raw) = img.paused.take() {
                        img.play_from(raw, None, clock);
                    }
                }
                _ => {}
            }
            if let Some(t) = seek_sec.filter(|t| t.is_finite()) {
                let raw = img.window.raw_at(t, duration);
                match img.paused.as_mut() {
                    Some(p) => *p = raw,
                    None => img.play_from(raw, Some(img.speed(clock)), clock),
                }
                img.seeking = true;
            }
            let position = img.playhead(clock);
            out = Some(ClipTransport {
                position_sec: if duration > 0.0 { position.rem_euclid(duration) } else { 0.0 },
                duration_sec: duration,
                fps,
                frames,
                rate: img.speed(clock) as f32,
                paused: img.paused.is_some(),
                window: img.window,
            });
        }
        out
    }

    /// Visit every video clip with where it stands, for `clip_sound.rs`. As of the last tick; the
    /// gain is its layer's fader, 0 when nothing draws it.
    pub fn playing_clips(&self, overrides: &ParamOverrides, visit: &mut dyn FnMut(crate::clip_sound::Playing)) {
        for (img, &drawn) in self.images.iter().zip(&self.drawn).filter(|(i, _)| i.duration_sec > 0.0 && i.feed.is_none()) {
            let raw = img.raw_playhead(self.clock);
            // The chain's clip may sit on a stage; the fader is the layer's.
            let fader = || layer_opacity(overrides, chain_of(&self.scene, &img.layer_id).unwrap_or(&img.layer_id), false);
            visit(crate::clip_sound::Playing {
                layer: &img.layer_id,
                path: &img.path,
                raw,
                pass_sec: img.window.pass_sec(img.duration_sec),
                position: img.playhead(self.clock).rem_euclid(img.duration_sec),
                rate: if img.paused.is_some() { 0.0 } else { img.speed(self.clock) },
                gain: if drawn { fader() } else { 0.0 },
            });
        }
    }

    /// Visit the feeds a drawing pass of this plan reads this frame (as of the last
    /// tick): the reader's own image, or the one its fade is leaving.
    pub fn drawn_feeds(&self, visit: &mut impl FnMut(&str)) {
        for (img, &drawn) in self.images.iter().zip(&self.drawn) {
            if let Some(name) = img.feed.as_deref().filter(|_| drawn) {
                visit(name);
            }
        }
        for fade in self.fades.iter().flatten().filter(|f| f.drawn) {
            if let Some(name) = fade.outgoing.as_ref().and_then(|o| o.feed.as_deref()) {
                visit(name);
            }
        }
        for r in &self.retiring {
            r.plan.drawn_feeds(visit);
        }
    }

    /// The first clip's stream and raw playhead, for tests of what a feed's clips do.
    #[cfg(test)]
    pub(crate) fn first_clip(&self) -> (Arc<Mutex<ImageSource>>, f64) {
        let img = self.images.iter().find(|i| i.source().is_clip()).expect("a clip");
        (Arc::clone(&img.source), img.playhead(self.clock))
    }

    #[cfg(test)]
    pub(crate) fn clip_clock(&self) -> f64 {
        self.clock.sec
    }

    /// What the `time` uniform reads now, and whether the piece is still held at its start.
    #[cfg(test)]
    pub(crate) fn piece_time(&self) -> (f64, bool) {
        (self.clock.sec - self.time_origin_sec, self.held_until.is_some())
    }

    /// Some layer of this plan reads a feed, whether it draws or not.
    pub fn reads_a_feed(&self) -> bool {
        self.images.iter().any(|i| i.feed.is_some())
    }

    /// Perf-monitor PM1 GPU-MB inventory of this plan's image inputs.
    pub fn image_gpu_bytes(&self) -> u64 {
        let outgoing = self.fades.iter().flatten().filter_map(|f| f.outgoing.as_ref());
        let retiring: u64 = self.retiring.iter().map(|r| r.plan.image_gpu_bytes()).sum();
        retiring + self.images.iter().chain(outgoing).map(LayerImage::gpu_bytes).sum::<u64>()
    }

    /// C5 clip uploads for a frame this plan renders: each clip a drawing
    /// pass samples asks its decoder for the playhead frame and encodes at
    /// most one staging→texture copy. Encode before [`Self::encode_composite`]
    /// into the same encoder; call [`Self::after_submit`] after the submit.
    /// Reads the per-image draw flags this frame's [`Self::tick`] computed.
    ///
    /// A clip this upload makes current (unmute, TAKE, a stream waking from
    /// idle) binds **this** frame: [`Self::tick`] judged it before the
    /// upload and wrote its passes unbound, so their slots get the bind
    /// flag patched in — one `write_buffer` over the patched slot range,
    /// only on such a transition frame. `write_buffer` lands before the
    /// submit's commands, so the composite reads the patched slot. Still
    /// "a clip binds only while current" (§2.4): the texture now holds
    /// the playhead frame.
    pub fn encode_uploads(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut newly_current = false;
        for (img, &drawn) in self.images.iter_mut().zip(&self.drawn) {
            // Muted / picked-out clips don't decode: no want, no upload.
            if drawn {
                img.advance(Some(&mut *encoder), self.clock);
                if !img.current {
                    let (on, seam) = img.shows(&img.source(), self.clock);
                    if let Some(mix) = seam.filter(|_| on) {
                        img.current = true;
                        img.seam_mix = mix;
                        newly_current = true;
                    }
                }
            }
        }
        for r in &mut self.retiring {
            r.plan.encode_uploads(gpu, encoder);
        }
        // A fade's outgoing clip plays on. No bind flag to watch: it had a
        // frame when it started, and a late one beats a blank.
        for fade in self.fades.iter().flatten().filter(|f| f.drawn) {
            if let Some(out) = &fade.outgoing {
                out.advance(Some(&mut *encoder), self.clock);
            }
        }
        if newly_current {
            self.clips_ready = self.images.iter().zip(&self.drawn).all(|(img, &d)| !d || img.current);
            if self.uniforms_fresh {
                self.bind_newly_current(gpu);
            }
        }
    }

    /// Set the bind flag on every drawing pass whose image is current but
    /// whose slot (written by this frame's tick) still says unbound, and
    /// upload the patched slot range.
    fn bind_newly_current(&mut self, gpu: &GpuContext) {
        let mut range: Option<(usize, usize)> = None;
        for pass in &self.layer_passes {
            let Some((i, b, enc)) = pass.image else { continue };
            if !pass.active || pass.opacity <= 0.0 || !self.images[i].current {
                continue;
            }
            let params = self.uniforms.params(pass.slot);
            if params.image_meta[0] != 0.0 {
                continue; // bound at tick already
            }
            let mut params = params.with_image(b, enc);
            params.seam[0] = self.images[i].seam_mix;
            self.uniforms.write(pass.slot, bytemuck::bytes_of(&params));
            let s = pass.slot;
            range = Some(range.map_or((s, s), |(lo, hi)| (lo.min(s), hi.max(s))));
        }
        if let Some((lo, hi)) = range {
            self.uniforms.upload_slots(gpu, lo, hi);
        }
    }

    /// Every clip a drawing pass samples shows its playhead frame (as of the
    /// last tick). The promote gate: a TAKE starts once this holds.
    pub fn clips_ready(&self) -> bool {
        self.clips_ready
    }

    /// Every `clip.energy` param has its clip's curve; until then it reads 0.
    pub fn clip_energy_ready(&self) -> bool {
        self.clip_follows.iter().all(|f| f.source.as_ref().is_none_or(|(_, e)| e.is_ready()))
    }

    /// Clip streams this plan opened (stills and stage outputs aren't).
    pub fn clip_count(&self) -> usize {
        self.images.iter().filter(|i| i.source().is_clip()).count()
    }

    /// A drawing pass samples a video clip (as of the last tick). Its
    /// decoders prefetch along the per-frame playhead stride, so a leg that
    /// renders sparsely (design at its preview's rate) is fed on the frames
    /// it sits out ([`Self::feed_clips`]): `Core` uses this to decide that.
    pub fn draws_clips(&self) -> bool {
        self.draws_clips
    }

    /// Return consumed clip staging slots to their decoders (re-map). Must
    /// follow the submit that carried [`Self::encode_uploads`]' copies.
    /// Returns whether the plan plays any clip — the caller then drives one
    /// `PollType::Poll` per frame (not one per leg) so the re-map callbacks
    /// fire.
    pub fn after_submit(&mut self) -> bool {
        let mut clips = false;
        for img in &self.images {
            let mut source = img.source();
            source.after_submit();
            clips |= source.is_clip();
        }
        for out in self.fades.iter().flatten().filter_map(|f| f.outgoing.as_ref()) {
            let mut source = out.source();
            source.after_submit();
            clips |= source.is_clip();
        }
        for r in &mut self.retiring {
            clips |= r.plan.after_submit();
        }
        clips
    }

}

/// What a layer's image inherits from `carry`'s plan: the predecessor's
/// image for the same layer + file (else the same file elsewhere on the same
/// `chain`), the playhead offset that keeps its position, and the playhead now.
///
/// `phase` is the other leg's plan, for a clip new to this leg: one the other
/// leg already plays (the same layer + file) starts at that copy's position,
/// not at its in point. So a fire's draft copy, built a beat after the wall's,
/// runs in phase with it, and the next TAKE doesn't step the wall back. Only a
/// build that knows its own clock (a carry) takes it.
///
/// `lead_sec` asks "as of that much later on both legs' clocks": where a
/// stream opened now must start to show the right frame when its build lands
/// (`image_jobs_for`). A build itself passes 0.
pub(super) fn image_target<'p>(
    carry: Carry<'p>,
    phase: Option<&PassPlan>,
    (layer_id, chain): (&str, &str),
    path: &Path,
    param: &ImageParam,
    clock: ClipClock,
    lead_sec: f64,
) -> (Option<&'p LayerImage>, Option<f64>) {
    let clock = clock.later(lead_sec);
    let same = |i: &&LayerImage| i.layer_id == layer_id && i.path == path;
    // Else the same file one step along the layer's chain: an effect added or
    // taken off in front of the clip moves it between the layer and its stages.
    let moved = |p: &'p PassPlan| {
        p.images.iter().find(|i| i.path == path && chain_of(&p.scene, &i.layer_id) == Some(chain))
    };
    let prev = carry.plan().and_then(|p| p.images.iter().find(same).or_else(|| moved(p)));
    let raw = match prev {
        // A new window (trim, loop mode, seamless fade) picks up on the clip time
        // it showed; the same window keeps the raw playhead, cycle and all.
        Some(i) if i.window != param.window => {
            Some(param.window.raw_continuing(&i.window, i.raw_playhead(clock), i.duration_sec))
        }
        Some(i) => Some(i.raw_playhead(clock)),
        None => {
            let other = phase
                .filter(|_| carry.plan().is_some())
                .and_then(|p| p.images.iter().find(same).map(|i| i.raw_playhead(p.clock.later(lead_sec))));
            other.or(param.restart.then_some(0.0))
        }
    };
    (prev, raw)
}

/// The raw playhead a clip's stream opens on. One that joins the clock beat-synced
/// needs the clip's length first, so it opens at its start and catches up.
pub(super) fn opens_at(raw: Option<f64>, param: &ImageParam, clock: ClipClock) -> f64 {
    raw.unwrap_or(if param.beats.is_some() { 0.0 } else { clock.sec * param.rate as f64 })
}

/// The scene layer whose chain `id` (a layer or one of its stages) is.
fn chain_of<'s>(scene: &'s SceneFile, id: &str) -> Option<&'s str> {
    scene.layers.iter().find(|l| l.id == id || l.stages.iter().any(|s| s.id == id)).map(|l| l.id.as_str())
}

/// C5: open, in parallel, every image `PassPlan::build` would otherwise
/// open one by one on the render thread — each layer's image that its
/// `carry` doesn't hand on as a live stream. Indexed by layer; `None` for
/// a layer with nothing to open (or whose effect/params don't resolve —
/// `build` reports that, or falls back to opening in line).
pub(super) fn open_new_images(
    gpu: &GpuContext,
    scene: &SceneFile,
    pack: &LoadedPack,
    registry: &EffectRegistry,
    scene_dir: &Path,
    carry: Carry<'_>,
    phase: Option<&PassPlan>,
) -> Vec<Option<Result<ImageSource>>> {
    let mut slots: Vec<Option<Result<ImageSource>>> = run_order(scene).iter().map(|_| None).collect();
    let jobs = image_jobs(scene, pack, registry, scene_dir, carry, phase, 0.0);
    if jobs.is_empty() {
        return slots;
    }
    let (index, jobs): (Vec<usize>, Vec<(PathBuf, f64, ClipWindow)>) = jobs.into_iter().unzip();
    for (bi, r) in index.into_iter().zip(ImageSource::open_many(gpu, &jobs)) {
        slots[bi] = Some(r);
    }
    slots
}

/// What a [`Carry::Fresh`] build of `scene` would open, as (run entry, job), for a
/// caller that opens them elsewhere and hands them to [`PassPlan::build_opened`].
pub fn fresh_image_jobs(
    scene: &SceneFile,
    pack: &LoadedPack,
    registry: &EffectRegistry,
    scene_dir: &Path,
) -> Vec<(usize, (PathBuf, f64, ClipWindow))> {
    image_jobs(scene, pack, registry, scene_dir, Carry::Fresh, None, 0.0)
}

/// What a build of `scene` under `carry` (and `phase`, see [`image_target`])
/// would open, as (run entry, job): the list a caller opens off the render
/// thread ([`ImageOpens`]) before [`PassPlan::build_with`]. `lead_sec` is how
/// far the clocks will have run by the time the build lands (the opens' own
/// latency, a TAKE's fade: `Core`), so a stream opens on the frame it will show
/// then instead of starting a frame or two stale. A clip that restarts at the
/// build, or is paused, opens where it is.
pub fn image_jobs_for(
    scene: &SceneFile,
    pack: &LoadedPack,
    registry: &EffectRegistry,
    scene_dir: &Path,
    carry: Carry<'_>,
    phase: Option<&PassPlan>,
    lead_sec: f64,
) -> Vec<(usize, (PathBuf, f64, ClipWindow))> {
    image_jobs(scene, pack, registry, scene_dir, carry, phase, lead_sec)
}

fn image_jobs(
    scene: &SceneFile,
    pack: &LoadedPack,
    registry: &EffectRegistry,
    scene_dir: &Path,
    carry: Carry<'_>,
    phase: Option<&PassPlan>,
    lead_sec: f64,
) -> Vec<(usize, (PathBuf, f64, ClipWindow))> {
    let clock = carry.plan().map_or(ClipClock::ZERO, |p| p.clock);
    let run = run_order(scene);
    let mut jobs: Vec<(usize, (PathBuf, f64, ClipWindow))> = Vec::new();
    for (bi, entry) in run.iter().enumerate().filter(|(_, e)| !e.fed) {
        let layer = &entry.spec;
        let Ok(def) = resolve_effect_def(layer, registry) else { continue };
        let Ok(resolved) = LayerEffect::from_params(def, &layer.params) else { continue };
        let Some(param) = layer_image(&resolved, pack, &layer.id).filter(|p| p.feed.is_none()) else { continue };
        let path = scene_dir.join(&param.clip);
        let (prev, raw) = image_target(carry, phase, (&layer.id, &entry.chain), &path, &param, clock, lead_sec);
        if !matches!((carry, prev), (Carry::Replace(_), Some(_))) {
            jobs.push((bi, (path, opens_at(raw, &param, clock.later(lead_sec)), param.window)));
        }
    }
    jobs
}

/// Images being opened on a worker thread ([`ImageSource::spawn_open_many`]), for a
/// build that can't hold a frame for them: (run entry, result) once done, handed to
/// [`PassPlan::build_with`] / [`PassPlan::build_opened`]. Dropping it drops the
/// streams with the thread, off the render thread.
pub struct ImageOpens {
    started: std::time::Instant,
    index: Vec<usize>,
    rx: crossbeam_channel::Receiver<Vec<Result<ImageSource>>>,
    done: Option<Vec<(usize, Result<ImageSource>)>>,
}

impl ImageOpens {
    /// `None` when there is nothing to open or the thread won't start: build
    /// (and open) in line then, the old cost.
    pub fn start(gpu: &GpuContext, jobs: Vec<(usize, (PathBuf, f64, ClipWindow))>) -> Option<Self> {
        if jobs.is_empty() {
            return None;
        }
        let (index, jobs): (Vec<usize>, Vec<_>) = jobs.into_iter().unzip();
        let rx = ImageSource::spawn_open_many(gpu, jobs)?;
        Some(Self { started: std::time::Instant::now(), index, rx, done: None })
    }

    /// How long since the opens started: at the landing, what a build waits for
    /// its images (the lead the next one aims its playheads by).
    pub fn age(&self) -> std::time::Duration {
        self.started.elapsed()
    }

    /// Finished, or gone: a worker that died leaves the results empty and the
    /// build opens in line.
    pub fn poll(&mut self) -> bool {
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

    /// The opened images, once [`Self::poll`] said done.
    pub fn take_done(&mut self) -> Option<Vec<(usize, Result<ImageSource>)>> {
        self.done.take()
    }

    /// Block until done (tests, which have no frame loop to wait across).
    #[cfg(test)]
    pub(crate) fn wait(&mut self) -> Option<Vec<(usize, Result<ImageSource>)>> {
        while !self.poll() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        self.take_done()
    }
}

/// What a layer's `image` input reads: the scene's param, else the descriptor's
/// default. The surface default is an absolute path: the pack need not sit under
/// the scene dir, and `pack_dir` is relative to the cwd when the scene path is
/// (`scene_dir.join` keeps an absolute path as it is).
pub(super) fn layer_image(resolved: &LayerEffect, pack: &LoadedPack, layer_id: &str) -> Option<ImageParam> {
    if let Some(param) = &resolved.image {
        return Some(param.clone());
    }
    let wants_surface = resolved.def.inputs.iter().any(|i| {
        matches!(i, crate::effects::InputSlot::Image { default: Some(ImageDefault::Surface), .. })
    });
    if !wants_surface {
        return None;
    }
    let manifest = &pack.manifest;
    let Some(file) = manifest.surface_lit.as_ref().or(manifest.surface.as_ref()) else {
        log::warn!("layer {layer_id:?}: reads the surface photo, but its pack has none");
        return None;
    };
    let clip = std::path::absolute(pack.pack_dir.join(file)).ok()?;
    ImageParam::parse(&serde_json::json!({
        "clip": clip.to_string_lossy(), "placement": "canvas", "fit": "stretch",
    }))
    .map_err(|e| log::warn!("layer {layer_id:?}: surface photo: {e:#}"))
    .ok()
}
