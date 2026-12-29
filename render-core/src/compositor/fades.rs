//! Clip fades and layers leaving: a layer's `image` changing crossfades, a removed
//! layer plays out on a plan of its own, a feed's piece takes over another.

use super::*;

impl LayerFade {
    /// The same fade on the plan that replaces this one, `incoming` re-indexed.
    fn continued(&self, incoming: Option<usize>) -> Self {
        Self {
            layer_id: self.layer_id.clone(),
            outgoing: self.outgoing.as_ref().map(LayerImage::handed_on),
            incoming,
            ..*self
        }
    }
}

/// The longest leaving layers wait for the clips that replace them. Without a limit they
/// never left a leg whose clips aren't all current: a draft nobody previews decodes
/// nothing, so each layer taken off it stayed, with its decoder thread and open file.
pub(super) const RETIRE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

impl PassPlan {
    /// The layers and stages a fade can cover, in plan order, and whether each is a
    /// stage. A stage fades only its own `image` changing (the clip a chain's first
    /// effect reads); a stage coming or going fades where its output is read.
    fn fading_layers(&self) -> Vec<(String, bool)> {
        let mut ids: Vec<(String, bool)> = Vec::new();
        for pass in self.layer_passes.iter().filter(|p| p.post.is_none()) {
            if !ids.iter().any(|(id, _)| *id == pass.layer_id) {
                ids.push((pass.layer_id.clone(), pass.stage.is_some()));
            }
        }
        ids
    }

    /// Where layer `id` draws: each region it lights and the shape that pass measures
    /// (the whole target for a merged layer, so merging the same regions differs too).
    fn lit_regions(&self, id: &str) -> Vec<(u32, &[u32])> {
        let mut lit: Vec<_> = self
            .layer_passes
            .iter()
            .filter(|p| p.layer_id == id && p.stage.is_none() && p.post.is_none())
            .map(|p| (p.region_slice, p.sdf_shape.as_slice()))
            .collect();
        lit.sort_unstable();
        lit
    }

    /// Does layer `id` play here what it plays in `other`: both without it, or both
    /// with the same image source (a clip, a still or a generator stage's output)?
    fn plays_like(&self, other: &PassPlan, id: &str) -> bool {
        let has = |p: &PassPlan| p.scene.layers.iter().any(|l| l.id == id);
        let image = |p: &PassPlan| p.images.iter().find(|i| i.layer_id == id).map(|i| i.path.clone());
        has(self) == has(other) && image(self) == image(other)
    }

    /// Call on a plan about to replace `prev` on the same leg: every layer whose
    /// image changed fades over `spec` (a layer that gains or loses its image
    /// fades from or to nothing; so does a stage that stays, for the clip its
    /// effect reads), a new layer fades in, a removed one fades out, a layer whose
    /// regions changed does both (its old version leaves while the new one enters:
    /// additive, so under the plain dissolve a region in both holds steady)
    /// (a shader clip is its own layer, so this is what crossfades it with a
    /// clip), and whatever `prev` had fading on an unchanged layer goes on
    /// undisturbed, so editing a dial mid-fade changes nothing.
    ///
    /// `follow` (the draft's edits): only a layer that now plays what that plan
    /// (the wall) plays fades, a fire or an auto-play step mirrored onto the draft,
    /// so PREVIEW shows the wall's transition; any other change cuts (a cue).
    ///
    /// `overrides`: the leg's pins as `prev` played them (a load's own pins land after
    /// this). What retires plays out under a copy of them: an FX-stack edit moves an
    /// effect's pins to its new id and clears the old one, so under the live table a
    /// stage that left would play out at full strength, whatever the operator had it at.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_clip_fades(
        &mut self,
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        registry: &EffectRegistry,
        scene_dir: &Path,
        prev: &mut PassPlan,
        spec: ClipFadeSpec,
        follow: Option<&PassPlan>,
        overrides: &ParamOverrides,
    ) {
        let cut = ClipFadeSpec { seconds: 0.0, ..spec };
        let mut retargeted: Vec<String> = Vec::new();
        // A layer that lost stages and whose own effect changed (the FX stack's last
        // effect removed: the stage before it now runs as the layer) can't fade at its
        // input: the effect that reads it may be the one that left the stage. It fades
        // like a layer whose regions moved: the old version out, the new one in.
        let reshaped: Vec<String> = self
            .scene
            .layers
            .iter()
            .filter(|now| {
                prev.scene.layers.iter().find(|l| l.id == now.id).is_some_and(|old| {
                    old.effect != now.effect && old.stages.iter().any(|s| !now.stages.iter().any(|n| n.id == s.id))
                })
            })
            .map(|l| l.id.clone())
            .collect();
        for (id, is_stage) in self.fading_layers() {
            let is_new = !prev.layer_passes.iter().any(|p| p.layer_id == id);
            if is_stage && is_new {
                continue;
            }
            let spec = if follow.is_none_or(|wall| self.plays_like(wall, &id)) { spec } else { cut };
            // New regions for a layer that stays: it enters like a new one, and
            // its old version plays out below.
            let moved = !is_stage && !is_new && (self.lit_regions(&id) != prev.lit_regions(&id) || reshaped.contains(&id));
            if moved && spec.seconds > 0.0 {
                retargeted.push(id.clone());
            }
            let is_new = is_new || moved;
            let incoming = self.images.iter().position(|i| i.layer_id == id);
            let previous = prev.images.iter().find(|i| i.layer_id == id);
            let running = prev.fades.iter().flatten().find(|f| f.layer_id == id);
            let unchanged = match (incoming, previous) {
                (Some(i), Some(p)) => self.images[i].path == p.path,
                (None, None) => true,
                _ => false,
            };
            // Who plays out: the running fade's outgoing clip when the layer
            // is unchanged, or when it still shows more than the clip it was
            // fading to (unless the operator just clicked back to that clip).
            let keep_outgoing = |r: &LayerFade| {
                r.mix < 0.5
                    && r.outgoing.as_ref().is_some_and(|o| {
                        incoming.is_none_or(|i| self.images[i].path != o.path)
                    })
            };
            let (fade, from_running) = if is_new || !unchanged && spec.seconds <= 0.0 {
                let enters = (is_new && spec.seconds > 0.0).then(|| LayerFade {
                    layer_id: id.clone(),
                    outgoing: None,
                    incoming,
                    seconds: spec.seconds,
                    mode: spec.mode,
                    started: None,
                    mix: 0.0,
                    drawn: true,
                    enters: true,
                });
                (enters, false)
            } else if unchanged {
                (running.map(|r| r.continued(incoming)), true)
            } else {
                let keep = running.is_some_and(keep_outgoing);
                let outgoing = if keep {
                    running.and_then(|r| r.outgoing.as_ref())
                } else {
                    previous
                };
                (
                    Some(LayerFade {
                        layer_id: id.clone(),
                        outgoing: outgoing.map(LayerImage::handed_on),
                        incoming,
                        seconds: spec.seconds,
                        mode: spec.mode,
                        started: None,
                        mix: 0.0,
                        drawn: true,
                        enters: false,
                    }),
                    keep,
                )
            };
            let Some(fade) = fade else { continue };
            // A clip without a frame yet would sample a zeroed texture (a
            // colour cast under HAP Q): it counts as nothing to fade from.
            let has_frame = fade.outgoing.as_ref().is_some_and(|o| o.source().has_frame());
            let slot = self.fades.len();
            self.fades.push(Some(fade));
            for k in 0..self.layer_passes.len() {
                if self.layer_passes[k].layer_id != id {
                    continue;
                }
                let region = self.layer_passes[k].region_slice;
                let before = prev.layer_passes.iter().find(|p| p.layer_id == id && p.region_slice == region);
                let from = before.and_then(|p| {
                    if from_running {
                        p.fade.and_then(|f| f.from)
                    } else {
                        p.image.map(|(_, place, encoding)| (place, encoding))
                    }
                });
                self.layer_passes[k].fade = Some(PassFade { slot, from: from.filter(|_| has_frame) });
                self.rebind(gpu, k);
            }
        }

        // Removed layers play out, on a plan of their own.
        self.retiring = std::mem::take(&mut prev.retiring);
        if spec.seconds <= 0.0 {
            return;
        }
        let drew = |id: &str| prev.layer_passes.iter().any(|p| p.layer_id == id && p.active && p.opacity > 0.0);
        let follows = |id: &str| follow.is_none_or(|wall| self.plays_like(wall, id));
        let removed: Vec<LayerSpec> = prev
            .scene
            .layers
            .iter()
            .filter(|l| {
                let gone = !self.scene.layers.iter().any(|n| n.id == l.id) && follows(&l.id);
                (gone || retargeted.contains(&l.id)) && drew(&l.id)
            })
            .cloned()
            .collect();
        // A layer that stays but left stages fades from their output (the fade above),
        // so they keep rendering for its length: the old chain up to the last stage
        // that left, never a stage the new chain still runs after it (that one draws
        // into the same output and memory here). Nothing left (a stage added, the
        // chain reordered): nothing retires, the fade reads outputs that carried over.
        let left_stages: Vec<LayerSpec> = prev
            .scene
            .layers
            .iter()
            .filter(|l| drew(&l.id) && follows(&l.id) && !retargeted.contains(&l.id))
            .filter_map(|l| {
                let now = self.scene.layers.iter().find(|n| n.id == l.id)?;
                let last_gone = l.stages.iter().rposition(|s| !now.stages.iter().any(|n| n.id == s.id))?;
                let mut old = l.clone();
                old.stages.truncate(last_gone + 1);
                Some(old)
            })
            .collect();
        let mut held: Option<Arc<ParamOverrides>> = None;
        for (layers, stages_only) in [(removed, false), (left_stages, true)] {
            if layers.is_empty() {
                continue;
            }
            let held = held.get_or_insert_with(|| {
                let copy = ParamOverrides::new();
                copy.copy_from(overrides);
                copy
            });
            // The master effects stay on the plan that replaces this one: what plays
            // out is drawn into its composite, under its post chain.
            let scene = SceneFile { layers, post: Vec::new(), ..prev.scene.clone() };
            match PassPlan::build(gpu, pack, &scene, registry, scene_dir, Carry::Replace(prev)) {
                Ok(mut plan) => {
                    plan.stages_only = stages_only;
                    plan.own_state_apart_from(gpu, self);
                    self.retiring.push(RetiringLayers {
                        plan: Box::new(plan),
                        overrides: Some(held.clone()),
                        seconds: spec.seconds,
                        mode: spec.mode,
                        started: None,
                        since: Instant::now(),
                        mix: 0.0,
                        head_start: 0.0,
                    });
                }
                // Whatever stopped them building (their effect just went): they cut.
                Err(e) => log::warn!("removed layers won't fade out: {e:#}"),
            }
        }
    }

    /// Take over a feed's target from the plan playing there (`feeds.rs`): the
    /// whole of `old` moves into `retiring`, under the overrides it played with, and
    /// this plan's layers enter over `spec`, one pointer swap with no rebuild. `begin_clip_fades` is the same idea
    /// layer by layer, for two versions of one scene; here nothing is shared.
    /// `seconds` 0 is a cut, and `old` drops here. Holding off the fade until the
    /// new clips show a frame is the existing gate in [`Self::advance_clip_fades`].
    ///
    /// Starts the piece from its beginning when it starts to show (at the swap for a
    /// cut, when the entering fade reaches [`ClipFadeSpec::shows_from`] otherwise):
    /// every clip at its in point and `time` at 0. A plan cued long ago was built at
    /// clock 0 and would otherwise join the transport wherever it is now.
    pub fn take_over(&mut self, old: Option<(PassPlan, Arc<ParamOverrides>)>, spec: ClipFadeSpec, clock: ClipClock) {
        self.clock = clock;
        // The piece starts from its beginning when it starts to show, not at the
        // swap: a black dip hides the first 60% of the fade, and the fade itself
        // waits for the first decoded frames. Until then clips hold their in
        // point (so that frame decodes) and `time` stays at 0.
        for img in &mut self.images {
            if img.source().is_clip() {
                img.paused = Some(0.0);
                img.step_sec = 0.0;
            }
        }
        self.held_until = Some(spec.shows_from());
        if spec.seconds <= 0.0 {
            self.release_start();
            return;
        }
        for (id, _) in self.fading_layers().into_iter().filter(|(_, is_stage)| !is_stage) {
            let slot = self.fades.len();
            let incoming = self.images.iter().position(|i| i.layer_id == id);
            self.fades.push(Some(LayerFade {
                layer_id: id.clone(),
                outgoing: None,
                incoming,
                seconds: spec.seconds,
                mode: spec.mode,
                started: None,
                mix: 0.0,
                drawn: true,
                enters: true,
            }));
            for pass in self.layer_passes.iter_mut().filter(|p| p.layer_id == id) {
                pass.fade = Some(PassFade { slot, from: None });
            }
        }
        let Some((mut old, overrides)) = old else { return };
        // No nesting: what `old` was still retiring carries on beside it, on its own
        // clock. A piece caught still fading in leaves from the level it reached.
        self.retiring.append(&mut old.retiring);
        let reached = old.fades.iter().flatten().filter(|f| f.enters).map(|f| f.mix.clamp(0.0, 1.0)).fold(1.0, f32::min);
        self.retiring.push(RetiringLayers {
            plan: Box::new(old),
            overrides: Some(overrides),
            seconds: spec.seconds,
            mode: spec.mode,
            started: None,
            since: Instant::now(),
            mix: 1.0 - reached,
            head_start: 1.0 - reached,
        });
    }

    /// A piece held by [`Self::take_over`] starts now: its clips run from their in
    /// point and `time` and `beats` count from 0.
    pub(super) fn release_start(&mut self) {
        let clock = self.clock;
        for img in &mut self.images {
            if img.source().is_clip() {
                img.play_from(0.0, None, clock);
                img.paused = None;
            }
        }
        self.time_origin = clock;
        self.held_until = None;
    }

    /// Still fading in or out: what a feed cleared with a fade waits for.
    pub fn is_fading(&self) -> bool {
        !self.retiring.is_empty() || !self.fades.is_empty()
    }

    /// Move every clip fade on (after this tick's clip readiness is known) and
    /// retire the finished ones: the last frame of a fade is plain `incoming`.
    pub(super) fn advance_clip_fades(&mut self, gpu: &GpuContext) {
        let now = Instant::now();
        for slot in 0..self.fades.len() {
            let Some(fade) = self.fades[slot].as_mut() else { continue };
            fade.drawn = self
                .layer_passes
                .iter()
                .any(|p| p.layer_id == fade.layer_id && p.active && p.opacity > 0.0);
            let incoming_shows = fade.incoming.is_none_or(|i| self.images[i].current);
            // P2: a new layer fades in once its first bake has landed, not while it waits.
            let baked = !self.bakes.iter().any(|b| b.layer_id == fade.layer_id && b.shown.is_none());
            if fade.started.is_none() && baked && (incoming_shows || !fade.drawn) {
                fade.started = Some(now);
            }
            fade.mix = fade.started.map_or(0.0, |s| (now - s).as_secs_f32() / fade.seconds);
            self.draws_clips |= fade.drawn && fade.outgoing.as_ref().is_some_and(|o| o.source().is_clip());
            if fade.mix < 1.0 {
                continue;
            }
            self.fades[slot] = None;
            for k in 0..self.layer_passes.len() {
                if self.layer_passes[k].fade.is_some_and(|f| f.slot == slot) {
                    self.layer_passes[k].fade = None;
                    self.rebind(gpu, k);
                }
            }
        }
        if let Some(from) = self.held_until {
            let mut entering = self.fades.iter().flatten().filter(|f| f.enters).peekable();
            let shows = entering.peek().is_none() || entering.any(|f| f.started.is_some() && f.mix >= from);
            if shows {
                self.release_start();
            }
        }
        if self.fades.iter().all(Option::is_none) {
            self.fades.clear();
        }
        let clips_ready = self.clips_ready;
        self.retiring.retain_mut(|r| {
            if r.started.is_none() && (clips_ready || now - r.since >= RETIRE_WAIT) {
                r.started = Some(now);
            }
            r.mix = r.head_start + r.started.map_or(0.0, |s| (now - s).as_secs_f32() / r.seconds);
            r.mix < 1.0
        });
    }

}
