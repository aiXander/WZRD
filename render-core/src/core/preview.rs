//! What the native preview shows (§1b): the view parameters a slot sets, the
//! leg demand it creates, the present itself, the Studio file preview
//! (`preview.file`), the JPEG `preview` channel capture and `preview.snapshot`.
//! The host owns §3.1 for the preview swapchain (`set_preview_visible`).

use super::*;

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

/// What the native preview view shows. One parameter block for every view —
/// the Show room's PREVIEW and WALL monitors, Align's program view and
/// Studio's file preview differ only in values. Set by the host alongside the
/// slot rect.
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
    /// Studio file preview: show the file opened with
    /// `preview.file` instead of any leg — the shell's `"studio"` slot sets
    /// it. Every other field is ignored, and neither leg renders for it.
    pub file: bool,
}

impl Default for PreviewParams {
    /// A plain monitor: the deck-toggle leg, no warp, no photo.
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

/// What the design leg does this frame ([`Core::design_demand`]): `render`
/// its composite, or only `feed` its clips their playhead (never both).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DesignDemand {
    pub(super) render: bool,
    pub(super) feed: bool,
}

/// A `preview.file` open in flight on its own thread
/// ([`Core::poll_file_preview`] lands it).
pub(super) struct FileOpening {
    path: PathBuf,
    rx: crossbeam_channel::Receiver<Vec<Result<ImageSource>>>,
    reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    started: Instant,
}

/// Studio file preview: one media file opened outside any scene and
/// played into the native preview while `PreviewParams::file` is set. Its
/// own decode thread (a clip) and playhead (wall clock since `opened` × `rate`,
/// looping, or `held` while `preview.seek` scrubs it); it never touches either leg.
/// Dropping it ends the decode thread.
pub(super) struct FilePreview {
    pub(super) path: PathBuf,
    pub(super) source: ImageSource,
    pub(super) bind_group: wgpu::BindGroup,
    /// When second 0 played: the open, moved by a `preview.seek` that plays on.
    pub(super) opened: Instant,
    /// A `preview.seek` holding the playhead here (seconds) until one plays on.
    pub(super) held: Option<f64>,
    /// Play speed (the monitor's rate slider, via `preview.seek`); 1 at open.
    pub(super) rate: f64,
}

impl FilePreview {
    /// Seconds into the file (unlooped; the clip source wraps it).
    fn playhead(&self) -> f64 {
        self.held.unwrap_or_else(|| self.opened.elapsed().as_secs_f64() * self.rate)
    }
}

/// The reflectance photo as the wall model reads it: the show's region gains baked
/// in (None without any), and the Wall correction's blurred copy of that
/// (`wall_model::correction_photo`, weighted by the regions' union). The masks come
/// from their files: the pack's atlas is freed once it's on the GPU.
pub(super) fn wall_photos(
    pack: &LoadedPack,
    calibration: &crate::wall_model::Calibration,
    photo: &[u8],
    width: u32,
    height: u32,
) -> (Option<Vec<u8>>, (Vec<u8>, u32, u32)) {
    let masks = read_masks(pack);
    let baked = wall_reflectance(pack, calibration, &masks, photo, width, height);
    let reflectance = baked.as_deref().unwrap_or(photo);
    let (w, h) = (width as usize, height as usize);
    let coverage = (!masks.is_empty()).then(|| {
        let mut union = vec![0u8; w * h];
        for (_, mask) in &masks {
            let (mw, mh) = (mask.width() as usize, mask.height() as usize);
            for y in 0..h {
                let row = &mask.as_raw()[(y * mh / h) * mw..][..mw];
                for x in 0..w {
                    let c = &mut union[y * w + x];
                    *c = (*c).max(row[x * mw / w]);
                }
            }
        }
        union
    });
    let correction = crate::wall_model::correction_photo(reflectance, width, height, coverage.as_deref());
    (baked, correction)
}

fn read_masks(pack: &LoadedPack) -> Vec<(&crate::pack::RegionEntry, image::GrayImage)> {
    let mut masks = Vec::with_capacity(pack.manifest.regions.len());
    for region in &pack.manifest.regions {
        let path = pack.pack_dir.join(&region.mask);
        match image::open(&path) {
            Ok(img) => masks.push((region, img.into_luma8())),
            Err(e) => log::warn!("wall model: mask {} unreadable: {e}", path.display()),
        }
    }
    masks
}

/// The photo with the show's region gains baked in; None without any.
fn wall_reflectance(
    pack: &LoadedPack,
    calibration: &crate::wall_model::Calibration,
    masks: &[(&crate::pack::RegionEntry, image::GrayImage)],
    lit: &[u8],
    width: u32,
    height: u32,
) -> Option<Vec<u8>> {
    if calibration.region_gain.is_empty() {
        return None;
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
impl Core {
    /// §5.6 — is anything consuming the design composite this frame? Both
    /// legs tick every frame (cheap; keeps transport/pick state coherent),
    /// but design's render passes only run on demand: every frame while a
    /// promote is pending/ramping (both composites must be current while the
    /// final pass lerps); otherwise only on the frames its consumers sample
    /// it — the native preview's (`preview_due`, the UI's 30 Hz) and the
    /// JPEG `preview` stream's capture frames (~15 Hz). In between, a leg
    /// drawing clips is **fed**: its clips get the frame's playhead, so the
    /// decoders prefetch along the per-frame stride and the next render
    /// finds its frame ready (`PassPlan::feed_clips`). A leg reading a feed
    /// stays per-frame while consumed: the feed's own clips aren't fed.
    pub(super) fn design_demand(&self, jpeg_subscribed: bool) -> DesignDemand {
        let idle = DesignDemand::default();
        if !self.two_leg {
            return idle;
        }
        let Some(plan) = self.design.as_ref().and_then(|d| d.plan.as_ref()) else {
            return idle;
        };
        if matches!(self.promote, PromotePhase::Pending { .. } | PromotePhase::Ramping { .. }) {
            return DesignDemand { render: true, feed: false };
        }
        let preview = self.preview_visible
            && !self.preview_params.program
            && !self.preview_params.file
            && self.preview_leg() == Leg::Design;
        let every = plan.draws_feeds();
        let render = (preview && (self.preview_due || every))
            || (jpeg_subscribed && (self.preview.capture_due() || every));
        DesignDemand {
            render,
            feed: !render && (preview || jpeg_subscribed) && plan.draws_clips(),
        }
    }

    /// Occluded path only — is anything consuming the **live** composite?
    /// While the projector window is buried nothing presents it, so it
    /// renders only for the native preview (LIVE, or the program view,
    /// which samples it through the final pass) or the single-leg JPEG
    /// stream (headless samples live), or for the LED link, whose tap samples
    /// it every frame (the LEDs keep following the show with the output off).
    /// The first visible `redraw`
    /// re-renders it from scratch, so skipping leaves nothing stale behind.
    pub(super) fn live_demand_occluded(&self, jpeg_subscribed: bool) -> bool {
        self.led_tap_wanted()
            || (self.preview_visible
                && !self.preview_params.file
                && (self.preview_params.program || self.preview_leg() == Leg::Live))
            || (!self.two_leg
                && self.plan.as_ref().is_some_and(|p| self.jpeg_wants(jpeg_subscribed, p)))
    }

    /// Single-leg (occluded) path: does the JPEG `preview` stream need `plan`
    /// (the leg it samples) rendered this frame? Only on capture frames
    /// (subscriber, interval up, nothing in flight) — except a plan drawing
    /// clips renders every frame while subscribed, since its decoders need a
    /// per-frame playhead (the design leg is fed instead: `design_demand`).
    pub(super) fn jpeg_wants(&self, subscribed: bool, plan: &PassPlan) -> bool {
        subscribed && (plan.draws_clips() || self.preview.capture_due())
    }

    /// The leg the native preview samples when it isn't the program view:
    /// the slot's explicit source (the Show room's PREVIEW pins design, WALL
    /// pins live), else the deck
    /// toggle. Always live on a single-leg run.
    pub(super) fn preview_leg(&self) -> Leg {
        if !self.two_leg {
            return Leg::Live;
        }
        self.preview_params
            .source
            .map(Leg::from)
            .unwrap_or(self.preview_source)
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
        self.perf.preview_reset();
        self.load_preview_photos();
        Ok(())
    }

    /// The surface photos only ever feed the preview, so they load on attach,
    /// not on headless runs. Missing or unreadable → the 1×1 black default,
    /// i.e. photo weight is moot.
    pub(super) fn load_preview_photos(&mut self) {
        let calibration = crate::wall_model::Calibration::load_for_show(scene_dir(&self.scene_path)).unwrap_or_else(|e| {
            log::warn!("wall model: {e:#}; using the default dials");
            Default::default()
        });
        let Some(gpu) = self.gpu.as_mut() else { return };
        gpu.set_wall_calibration(&calibration);
        self.wall_photos_loaded = true;
        // The Wall correction divides by the reflectance: the lit crop, else the dark photo.
        let mut correction = None;
        if let Some(rel) = self.pack.manifest.surface.as_deref() {
            let path = self.pack.pack_dir.join(rel);
            match image::open(&path) {
                Ok(img) => {
                    let rgba = img.to_rgba8();
                    gpu.set_surface_photo(rgba.as_raw(), rgba.width(), rgba.height(), &self.pack.coverage);
                    if self.pack.manifest.surface_lit.is_none() {
                        let (w, h) = rgba.dimensions();
                        correction = Some(wall_photos(&self.pack, &calibration, rgba.as_raw(), w, h).1);
                    }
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
                    let (reflectance, blurred) = wall_photos(&self.pack, &calibration, rgba.as_raw(), w, h);
                    gpu.set_surface_photo_lit(rgba.as_raw(), reflectance.as_deref().unwrap_or(rgba.as_raw()), w, h, &self.pack.coverage);
                    correction = Some(blurred);
                }
                Err(e) => log::warn!("lit surface photo {} unreadable: {e}", path.display()),
            }
        }
        if let Some((rgba, w, h)) = correction {
            gpu.set_correction_photo(&rgba, w, h);
        }
        gpu.set_preview_lit(self.preview_params.surface_lit);
    }

    /// Headless runs never attach a preview, so the photos load the first time the
    /// Wall correction is turned up (a one-off decode + blur on the render thread).
    pub(super) fn load_wall_photos_on_demand(&mut self) {
        if !self.wall_photos_loaded && self.wall_correction.get() > 0.0 && self.gpu.is_some() {
            self.load_preview_photos();
        }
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
        self.perf.set_preview_hz(hz);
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
        if visible && !self.preview_params.file {
            if let Some(old) = self.file_opening.take() {
                let _ = old.reply.send(Err("file preview closed (a leg view took the slot)".into()));
            }
            if self.file_preview.take().is_some() {
                log::info!("file preview closed (a leg view took the slot)");
            }
        }
        if self.preview_visible != visible {
            self.perf.preview_reset();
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

    /// `preview.file {path | null}` (studio plan P1): open one HAP/DXV clip
    /// (or a PNG/JPEG still) outside any scene for the Studio monitor, or
    /// close it. Relative paths resolve against the scene dir. Shown only
    /// while the slot's `PreviewParams::file` is set; never touches a leg.
    ///
    /// The open (file read, first-frame decode or whole-still decode, GPU
    /// creation) runs on its own thread, never the render thread: the reply
    /// goes out from [`Self::poll_file_preview`] once it lands, and the
    /// previous file shows until then. Latest wins: a newer `preview.file`
    /// (or a close) answers a pending one with a "superseded" error.
    pub fn cmd_preview_file(&mut self, path: Option<String>, reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>) {
        if let Some(old) = self.file_opening.take() {
            let _ = old.reply.send(Err(format!("superseded by a newer preview.file ({})", old.path.display())));
        }
        let Some(raw) = path else {
            if let Some(old) = self.file_preview.take() {
                log::info!("file preview closed ({})", old.path.display());
            }
            let _ = reply.send(Ok(serde_json::json!({ "path": null })));
            return;
        };
        let Some(gpu) = self.gpu.as_ref() else {
            let _ = reply.send(Err("no GPU context".into()));
            return;
        };
        let path = scene_dir(&self.scene_path).join(&raw);
        let started = Instant::now();
        let job = vec![(path.clone(), 0.0, crate::video::ClipWindow::FULL)];
        match ImageSource::spawn_open_many(gpu, job) {
            Some(rx) => self.file_opening = Some(FileOpening { path, rx, reply, started }),
            // No thread: open in line, the old cost.
            None => {
                let opened = ImageSource::open(gpu, &path, 0.0, crate::video::ClipWindow::FULL);
                let _ = reply.send(self.land_file_preview(path, opened, started));
            }
        }
    }

    /// Per `poll_inbound`: land a `preview.file` open that finished.
    pub(super) fn poll_file_preview(&mut self) {
        use crossbeam_channel::TryRecvError;
        let Some(opening) = self.file_opening.as_ref() else { return };
        let opened = match opening.rx.try_recv() {
            Ok(mut results) if !results.is_empty() => results.swap_remove(0),
            Ok(_) | Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("opening the file panicked")),
            Err(TryRecvError::Empty) => return,
        };
        let FileOpening { path, reply, started, .. } = self.file_opening.take().expect("checked above");
        let _ = reply.send(self.land_file_preview(path, opened, started));
    }

    /// Show an opened file (or drop the previous one on a failed open, as a
    /// bad file always did) and build the `preview.file` reply.
    fn land_file_preview(
        &mut self,
        path: PathBuf,
        opened: Result<ImageSource>,
        started: Instant,
    ) -> Result<serde_json::Value, String> {
        // The previous stream goes either way: its thread ends on disconnect.
        self.file_preview = None;
        let gpu = self.gpu.as_ref().ok_or("no GPU context")?;
        let source = opened.map_err(|e| format!("{e:#}"))?;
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
            held: None,
            rate: 1.0,
        });
        Ok(reply)
    }

    /// `preview.seek` — move the Studio monitor's playhead to `t` seconds and hold
    /// it there (`play: false`, a scrub) or play on from it, at `rate` × speed when
    /// given (0.1–16; else the file's current rate). An error with no file open.
    pub fn cmd_preview_seek(&mut self, t: f64, play: bool, rate: Option<f64>) -> Result<serde_json::Value, String> {
        let f = self.file_preview.as_mut().ok_or("no file is open in the preview")?;
        if !t.is_finite() {
            return Err("t must be a finite number of seconds".into());
        }
        if let Some(r) = rate {
            if !r.is_finite() {
                return Err("rate must be a finite number".into());
            }
            f.rate = r.clamp(0.1, 16.0);
        }
        let t = t.max(0.0);
        if play {
            let now = Instant::now();
            f.opened = now.checked_sub(std::time::Duration::from_secs_f64(t / f.rate)).unwrap_or(now);
            f.held = None;
        } else {
            f.held = Some(t);
        }
        Ok(serde_json::json!({ "t": t, "playing": play, "rate": f.rate }))
    }

    /// The file preview's contain-fit uniform for the current drawable.
    pub(super) fn file_uniforms(&self) -> FilePreviewUniforms {
        let target = self.gpu.as_ref().and_then(|g| g.preview_size()).unwrap_or((1, 1));
        match &self.file_preview {
            Some(f) => FilePreviewUniforms::contain(f.source.size(), target, f.source.encoding()),
            None => FilePreviewUniforms::empty(),
        }
    }

    /// Studio file preview present (P1): upload the playhead frame, blit.
    pub(super) fn present_file_preview(&mut self) {
        let uniforms = self.file_uniforms();
        let write = (!self
            .last_file_uniforms
            .is_some_and(|u| bytemuck::bytes_of(&u) == bytemuck::bytes_of(&uniforms)))
        .then_some(uniforms);
        self.last_file_uniforms = Some(uniforms);
        let ts = self.gpu_timer.as_mut().and_then(|t| t.writes(GpuPass::Preview));
        let Some(gpu) = self.gpu.as_ref() else { return };
        let (file, playhead) = match self.file_preview.as_mut() {
            Some(f) => {
                let playhead = f.playhead();
                (Some((&mut f.source, &f.bind_group)), playhead)
            }
            None => (None, 0.0),
        };
        let on_surface = gpu.preview_is_surface();
        match gpu.render_preview_file(file, playhead, write, ts) {
            Ok(true) => {
                if let Some(f) = self.file_preview.as_mut() {
                    f.source.after_submit();
                }
                if on_surface {
                    self.perf.note_preview_present();
                }
            }
            Ok(false) => {}
            Err(e) => log::warn!("file preview present failed: {e:?}"),
        }
    }

    /// Blit + present the preview if attached and visible. Errors degrade
    /// to a log line — the preview must never take the projector down.
    /// What it shows comes from the host's `PreviewParams` (D3): the program
    /// view runs the projector's exact uniforms (mix, live masters, warp,
    /// test pattern); otherwise one leg with that leg's own brightness /
    /// saturation masters (DESIGN was un-mastered until 2026-10-25 — the
    /// Master/Sat faders then did nothing visible while authoring) — then
    /// dim / photo / light weights.
    pub(super) fn present_preview(&mut self) {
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
        let extra = self.preview_extra(gpu);
        // Upload only on change (masters, mix, params move rarely).
        let write = !self.last_preview_uniforms.is_some_and(|(i, u, x)| {
            i == input
                && bytemuck::bytes_of(&u) == bytemuck::bytes_of(&uniforms)
                && bytemuck::bytes_of(&x) == bytemuck::bytes_of(&extra)
        });
        self.last_preview_uniforms = Some((input, uniforms, extra));
        let ts = self.gpu_timer.as_mut().and_then(|t| t.writes(GpuPass::Preview));
        match gpu.render_preview(input, uniforms, extra, write, ts) {
            Ok(true) if gpu.preview_is_surface() => self.perf.note_preview_present(),
            Ok(_) => {}
            Err(e) => log::warn!("preview present failed: {e:?}"),
        }
    }

    /// The slot's own dials over the picture: dim, photo, surface.
    fn preview_extra(&self, gpu: &crate::gpu::GpuContext) -> PreviewExtraUniforms {
        let p = self.preview_params;
        PreviewExtraUniforms::new(p.dim, p.photo_weight, p.light_weight)
            .with_surface(p.surface, gpu.wall_luma(), gpu.room_gain(), gpu.wall_dials())
    }

    pub(super) fn preview_uniforms(&self) -> (PreviewInput, FinalPassUniforms) {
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
        // The Wall correction too: it's what the wall gets, whichever leg is shown.
        let wall = self.gpu.as_ref().and_then(|g| g.wall_correction_inputs());
        let uniforms = uniforms
            .with_edge_fade(fade, self.composite_size())
            .with_wall_correction(self.wall_correction.get(), wall);
        (PreviewInput::Leg(leg), uniforms)
    }

    /// §5.6 blanket leg rule: the JPEG `preview` channel is an authoring
    /// surface, so it samples the design composite in two-leg mode. Also
    /// drives in-flight `preview.snapshot` readbacks. `fresh` = the sampled
    /// composite was rendered this frame; a stream capture only kicks off
    /// then (demand-gated legs sit frames out).
    pub(super) fn capture_preview_jpeg(&mut self, subscribed: bool, fresh: bool) {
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
    ///
    /// `wall`: the live leg whatever the slot shows, also while it is hidden (an
    /// agent playing the wall must not lose its eyes when the operator changes
    /// rooms). Hold a `light` subscription meanwhile, or a hidden output may
    /// leave the live leg unrendered.
    pub fn cmd_preview_snapshot(
        &mut self,
        width: Option<u32>,
        wall: bool,
        reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    ) {
        let slot = self.preview_params;
        if wall {
            self.preview_params = PreviewParams { source: Some(PreviewSource::Live), program: false, file: false, ..slot };
        }
        self.snapshot_view(width, wall, reply);
        self.preview_params = slot;
    }

    fn snapshot_view(
        &mut self,
        width: Option<u32>,
        wall: bool,
        reply: crossbeam_channel::Sender<Result<serde_json::Value, String>>,
    ) {
        let (input, uniforms) = self.preview_uniforms();
        let Some(gpu) = self.gpu.as_ref() else {
            let _ = reply.send(Err("no GPU context".into()));
            return;
        };
        let Some((sw, sh)) = gpu.preview_size().filter(|_| wall || self.preview_visible) else {
            let _ = reply.send(Err(
                "no native preview slot is visible (open a room with a monitor/surface/warp view)".into(),
            ));
            return;
        };
        let (sw, sh) = if wall { self.composite_size() } else { (sw, sh) };
        let w = width.unwrap_or(sw.min(1024)).clamp(16, 4096);
        let h = ((w as f64 * sh as f64 / sw.max(1) as f64).round() as u32).max(1);
        if wall {
            gpu.write_preview_uniforms(input, uniforms, self.preview_extra(gpu));
            self.last_preview_uniforms = None; // the slot's own come back with its next present
        }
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
                PreviewInput::Leg(leg) => leg.as_str(),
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

    /// Does the native preview present this frame? Only a view of the design
    /// leg keeps the UI rate cap, because there the cap also paces the design
    /// leg's render (§2.6). A view of the wall (the live leg or the program
    /// pass) is one blit of a leg that renders anyway, so it presents every
    /// projector frame: measured free on the M2 in the gig's topology (fey,
    /// 10 layers + 5 master FX: 0 output drops at either rate, same GPU and
    /// CPU), and a 30 Hz cap made a 24 fps clip step 67/33/33/33 ms on the
    /// operator's monitor. The Studio file monitor plays at its own rate.
    pub(super) fn preview_is_due(&mut self) -> bool {
        if !self.preview_visible {
            return false;
        }
        let p = self.preview_params;
        if p.file || p.program || self.preview_leg() == Leg::Live {
            return true;
        }
        self.preview_gate.due(Instant::now())
    }

    /// Did the composite the JPEG stream samples render this frame? Design
    /// in two-leg mode (a missing design plan leaves nothing to wait for,
    /// so its texture is captured as is), live headless.
    pub(super) fn jpeg_source_fresh(&self, live_rendered: bool, design_rendered: bool) -> bool {
        if self.two_leg {
            design_rendered || self.design.as_ref().and_then(|d| d.plan.as_ref()).is_none()
        } else {
            live_rendered
        }
    }
}
