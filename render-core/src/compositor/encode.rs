//! Encoding a plan's frame: chain stages, ticks and memory updates, then the
//! composite (and a layer alone, for thumbnails).

use super::*;
use crate::memory::color_pass;

/// Pass `k` of `count` in one timed span: the first begins it, the last ends it, the
/// ones between carry no writes (wgpu refuses writes with neither index set).
fn span_writes<'a>(
    writes: Option<&wgpu::RenderPassTimestampWrites<'a>>,
    k: usize,
    count: usize,
) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
    let w = writes?;
    let begin = w.beginning_of_pass_write_index.filter(|_| k == 0);
    let end = w.end_of_pass_write_index.filter(|_| k + 1 == count);
    (begin.is_some() || end.is_some()).then_some(wgpu::RenderPassTimestampWrites {
        query_set: w.query_set,
        beginning_of_pass_write_index: begin,
        end_of_pass_write_index: end,
    })
}

impl PassPlan {
    /// One layer's tick (K12) into `encoder`, rendering the slots' front texture
    /// through its tick pass's alternate bind group (the old front: last frame's
    /// values), or, when the pass's memory flipped this frame, the alternate reading
    /// last frame's memory too (so `sample_feedback` inside `tick` is last frame's,
    /// like `slot`).
    fn encode_tick(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        k: usize,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let ls = &self.slot_sets[k];
        let Some(lp) = ls.tick_pass.map(|i| &self.layer_passes[i]) else { return };
        // The effect lost its `tick` in an edit the registry hasn't caught up with.
        let Some(tick) = gpu.pipeline_cache.get(&lp.pipeline_key).and_then(|p| p.tick.as_ref()) else { return };
        let Some((main, read)) = lp.slots_alt.as_ref() else { return };
        let flipped = lp.memory.is_some_and(|m| self.memories[m].run && self.memories[m].shape.steps & 1 == 1);
        let bind_group = if flipped { read.as_ref().unwrap_or(main) } else { main };
        ls.slots.encode_tick(encoder, ls.bound_front, tick, bind_group, timestamp_writes);
    }

    /// Render passes one memory's update takes this frame: each step, and after each
    /// the mips of the texture it wrote when the memory keeps them.
    fn update_passes(&self, m: usize) -> usize {
        let lm = &self.memories[m];
        lm.shape.steps.max(1) as usize * (1 + lm.mip_passes())
    }

    /// Render passes a pass's soft image takes this frame: the copy and its mips, on
    /// the frames it is remade.
    fn soft_passes(&self, lp: &LayerPass) -> usize {
        lp.soft.map(|s| &self.softs[s]).filter(|s| s.drawn).map_or(0, |s| 1 + s.soft.chain().passes())
    }

    /// One layer's soft image for this frame (`sample_image_blur`): each pass of the
    /// layer that runs its effect copies its `image`, exactly as `sample_image` returns
    /// it (or draws what the effect's own `fn blur_source` returns), into level 0
    /// (cleared first, each draw scissored to where its picture lands), then the mips. After the layer's image is ready (a clip's upload, the stage
    /// upstream, the composite for a master effect), before its tick, update and draw.
    /// `writes` + `k`/`count` place the passes in a timed span; returns how many it
    /// encoded.
    fn encode_soft(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        s: usize,
        writes: Option<&wgpu::RenderPassTimestampWrites<'_>>,
        k: usize,
        count: usize,
    ) -> usize {
        let chain = self.softs[s].soft.chain();
        let stages_only = self.stages_only;
        {
            let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
            let mut pass = color_pass(encoder, "soft image", chain.base(), clear, span_writes(writes, k, count));
            for lp in self.layer_passes.iter().filter(|p| {
                p.soft == Some(s) && p.active && p.opacity > 0.0 && !p.bypass && (p.stage.is_some() || !stages_only)
            }) {
                let Some(soften) = lp.soften.as_ref() else { continue };
                let [x, y, w, h] = self.soft_scissor(gpu, lp);
                if w == 0 || h == 0 {
                    continue;
                }
                let own = gpu.pipeline_cache.get(&lp.pipeline_key).and_then(|p| p.soften.as_ref());
                pass.set_pipeline(own.unwrap_or(&gpu.soften_pipeline));
                pass.set_scissor_rect(x, y, w, h);
                pass.set_bind_group(0, soften, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        chain.encode(&gpu.mips, encoder, |j| span_writes(writes, k + 1 + j, count));
        1 + chain.passes()
    }

    /// Where a pass's picture lands in its layer's soft image, in canvas pixels
    /// `[x, y, w, h]`: its image's box (and the box of the clip a fade is leaving), a
    /// pixel wider; the whole canvas for a mirror-tiled image, which has no edge.
    /// Without an image (an effect with its own `fn blur_source`): where the pass
    /// draws, the whole canvas for a canvas layer.
    fn soft_scissor(&self, gpu: &GpuContext, lp: &LayerPass) -> [u32; 4] {
        let canvas = (gpu.composite_width, gpu.composite_height);
        let Some((_, rect, _)) = lp.image else { return lp.scissor.unwrap_or([0, 0, canvas.0, canvas.1]) };
        let from = lp.fade.and_then(|f| f.from).map(|(r, _)| r);
        let mut bounds: Option<[u32; 4]> = None;
        for r in std::iter::once(rect).chain(from) {
            if r.mode & (crate::gpu::IMAGE_MIRROR_X | crate::gpu::IMAGE_MIRROR_Y) != 0 {
                return [0, 0, canvas.0, canvas.1];
            }
            // A flipped box runs backwards.
            let [x0, y0, x1, y1] = r.uv;
            let [x, y, w, h] = box_scissor([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)], canvas);
            bounds = Some(match bounds {
                None => [x, y, x + w, y + h],
                Some([a, b, c, d]) => [a.min(x), b.min(y), c.max(x + w), d.max(y + h)],
            });
        }
        bounds.map_or([0; 4], |[a, b, c, d]| [a, b, c - a, d - b])
    }

    /// Render this plan's chain stages, upstream first, into their outputs, then the
    /// memory updates: after [`Self::encode_uploads`] (a stage or an update may play
    /// a clip), before the composite that reads them. A stage with `update` runs it
    /// just before its own pass (it may read the stage upstream); the layers' updates
    /// follow every stage (shader-memory K1, K4). Costs two branches without any.
    pub fn encode_stages(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        timer: &mut Option<crate::gpu_timing::GpuTimer>,
    ) {
        for r in &self.retiring {
            r.plan.encode_stages(gpu, encoder, &mut None);
        }
        // An operator's Clear or a TAKE's fresh start lands on the frame the layer draws.
        for lm in self.memories.iter().filter(|m| m.drawn) {
            if let Some(mem) = &lm.memory {
                let mut mem = memory::lock(mem);
                if mem.pending_clear {
                    mem.encode_clear(encoder);
                }
            }
        }
        for ls in self.slot_sets.iter().filter(|s| s.drawn) {
            if ls.slots.state().pending_clear {
                ls.slots.encode_clear(encoder);
            }
        }
        // A cleared, seeded or copied memory's mips (`sample_feedback_blur`) follow
        // its level 0 before anything reads them: rare, so untimed.
        for lm in self.memories.iter().filter(|m| m.drawn) {
            let Some(mem) = &lm.memory else { continue };
            let mut mem = memory::lock(mem);
            if mem.mips_stale {
                for k in 0..2 {
                    if let Some(chain) = mem.chain(k) {
                        chain.encode(&gpu.mips, encoder, |_| None);
                    }
                }
                mem.mips_stale = false;
            }
        }
        // K12: a tick runs before its layer's updates; a stage's just before its own.
        let ticks_here = |i: usize| self.slot_sets.iter().position(|s| s.run && s.tick_pass == Some(i));
        let running: Vec<(usize, &LayerPass)> = self
            .layer_passes
            .iter()
            .enumerate()
            .take_while(|(_, p)| p.stage.is_some())
            .filter(|(_, p)| p.stage_out.is_some())
            .collect();
        if !running.is_empty() {
            // One timed span over every stage pass (and their ticks and updates): begin
            // on the first render pass, end on the last.
            let updates: usize = running
                .iter()
                .filter_map(|(_, p)| p.memory.filter(|&m| self.memories[m].run))
                .map(|m| self.update_passes(m))
                .sum();
            let ticks = running.iter().filter(|(i, _)| ticks_here(*i).is_some()).count();
            let softs: usize = running.iter().map(|(_, p)| self.soft_passes(p)).sum();
            let count = running.len() + updates + ticks + softs;
            let writes = timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Stages));
            let span = |k: usize| span_writes(writes.as_ref(), k, count);
            let mut k = 0;
            for (i, lp) in running {
                // A stage's soft image: the stage upstream (or its clip) is ready here.
                if let Some(s) = lp.soft.filter(|&s| self.softs[s].drawn) {
                    k += self.encode_soft(gpu, encoder, s, writes.as_ref(), k, count);
                }
                if let Some(s) = ticks_here(i) {
                    self.encode_tick(gpu, encoder, s, span(k));
                    k += 1;
                }
                if let Some(m) = lp.memory.filter(|&m| self.memories[m].run) {
                    k += self.encode_update(gpu, encoder, m, writes.as_ref(), k, count);
                }
                self.draw_stage(gpu, encoder, lp, span(k));
                k += 1;
            }
        }
        // The layers' own soft images, after every stage (a layer's image may be one's
        // output), before any tick or update (either may read it). GPU pass `soft`.
        let layer_softs: Vec<usize> = (0..self.softs.len())
            .filter(|&s| {
                self.softs[s].drawn && self.layer_passes.iter().any(|p| p.soft == Some(s) && p.stage.is_none() && p.post.is_none())
            })
            .collect();
        if !layer_softs.is_empty() {
            let count: usize = layer_softs.iter().map(|&s| 1 + self.softs[s].soft.chain().passes()).sum();
            let writes = timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Soft));
            let mut k = 0;
            for s in layer_softs {
                k += self.encode_soft(gpu, encoder, s, writes.as_ref(), k, count);
            }
        }
        // The layers' own ticks (K12), before any update: one render pass each (+ a
        // 1 KB copy). GPU pass `slots`.
        let layer_ticks: Vec<usize> = (0..self.slot_sets.len())
            .filter(|&s| {
                let ls = &self.slot_sets[s];
                ls.run && ls.tick_pass.is_some_and(|i| self.layer_passes[i].stage.is_none() && self.layer_passes[i].post.is_none())
            })
            .collect();
        if !layer_ticks.is_empty() {
            let writes = timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Slots));
            let count = layer_ticks.len();
            for (k, s) in layer_ticks.into_iter().enumerate() {
                self.encode_tick(gpu, encoder, s, span_writes(writes.as_ref(), k, count));
            }
        }
        // The layers' own updates: one render pass per memory, one scissored draw
        // per drawing region (K4). GPU pass `memory`.
        let layer_updates: Vec<usize> = (0..self.memories.len())
            .filter(|&m| {
                self.memories[m].run
                    && self.layer_passes.iter().any(|p| p.memory == Some(m) && p.stage.is_none() && p.post.is_none())
            })
            .collect();
        if layer_updates.is_empty() {
            return;
        }
        // One timed span over every step of every memory.
        let count: usize = layer_updates.iter().map(|&m| self.update_passes(m)).sum();
        let writes = timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Memory));
        let mut k = 0;
        for m in layer_updates {
            k += self.encode_update(gpu, encoder, m, writes.as_ref(), k, count);
        }
    }

    /// One memory's update (K1, K4, K13): its `steps` render passes back to back, so
    /// step n + 1 reads step n's picture; the last renders into the front texture
    /// (flipped by this frame's tick), each step into the texture the next one reads.
    /// One draw per drawing pass per step, scissored to that region's box, through the
    /// bind group reading the other texture: `memory_read` for a step with an even
    /// number of steps after it, else the main `bind_group` (it reads the front). Each
    /// draw's instance is that number (`_memory_back`, for `feedback_age`). Textures
    /// load first, so what no region drew keeps its picture. A memory with mips
    /// (`sample_feedback_blur`) remakes the written texture's after each step, so the
    /// next step, and `effect()`, read a blur of the picture just written. `writes` +
    /// `k`/`count` place the passes in a timed span; returns how many passes it encoded.
    fn encode_update(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        m: usize,
        writes: Option<&wgpu::RenderPassTimestampWrites<'_>>,
        k: usize,
        count: usize,
    ) -> usize {
        let lm = &self.memories[m];
        let Some(shared) = &lm.memory else { return 0 };
        let mem = memory::lock(shared);
        let steps = lm.shape.steps.max(1);
        let stages_only = self.stages_only;
        let per_step = 1 + lm.mip_passes();
        for step in 0..steps {
            let back = steps - 1 - step;
            let target = if back.is_multiple_of(2) { mem.front } else { 1 - mem.front };
            let at = k + step as usize * per_step;
            let mut pass = color_pass(encoder, "memory update", mem.target(target), wgpu::LoadOp::Load, span_writes(writes, at, count));
            for lp in self.layer_passes.iter().filter(|p| {
                p.memory == Some(m) && p.active && p.opacity > 0.0 && (p.stage.is_some() || !stages_only)
            }) {
                // The effect lost its `update` in an edit the registry hasn't caught up with.
                let Some(update) = gpu.pipeline_cache.get(&lp.pipeline_key).and_then(|p| p.update.as_ref()) else { continue };
                let Some(read) = lp.memory_read.as_ref() else { continue };
                let read = if back.is_multiple_of(2) { read } else { &lp.bind_group };
                let [x, y, w, h] = lp.update_scissor;
                if w == 0 || h == 0 {
                    continue;
                }
                pass.set_pipeline(update);
                pass.set_scissor_rect(x, y, w, h);
                pass.set_bind_group(0, read, &[]);
                pass.draw(0..3, back..back + 1);
            }
            drop(pass);
            if let Some(chain) = mem.chain(target) {
                chain.encode(&gpu.mips, encoder, |j| span_writes(writes, at + 1 + j, count));
            }
        }
        steps as usize * per_step
    }

    /// Encode the per-layer composite pass into `encoder`, targeting
    /// `target_view` — the plan's own leg composite (§5.6: live and design
    /// each own a target). Shared by the presented path and the
    /// occluded/offscreen path; `Core` owns pass ordering.
    pub fn encode_composite(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let clear = wgpu::LoadOp::Clear(self.clear_color);
        let mut pass = color_pass(encoder, "composite pass", target_view, clear, timestamp_writes);
        let layers = |p: &LayerPass| p.stage.is_none() && p.post.is_none();
        self.draw_passes(gpu, &mut pass, true, layers);
        for r in self.retiring.iter().filter(|r| !r.plan.stages_only) {
            // `draw_passes` starts from the full-target scissor.
            pass.set_scissor_rect(0, 0, gpu.composite_width, gpu.composite_height);
            r.plan.draw_passes(gpu, &mut pass, true, layers);
        }
    }

    /// A leg's picture into `target_view`: the composite, then the master effects
    /// over it when any runs ([`Self::encode_post`]). The composite is timed as
    /// `pass`, the master effects as `post`.
    pub fn encode_picture(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        timer: &mut Option<crate::gpu_timing::GpuTimer>,
        pass: crate::perf::GpuPass,
    ) {
        let running = self.post_running(gpu);
        // The layers composite into the picture the first running master effect reads.
        let Some(input) = running.first().and_then(|(_, p)| p.image).map(|(i, _, _)| i) else {
            let writes = timer.as_mut().and_then(|t| t.writes(pass));
            self.encode_composite(gpu, encoder, target_view, writes);
            return;
        };
        {
            let input = self.images[input].source();
            let writes = timer.as_mut().and_then(|t| t.writes(pass));
            self.encode_composite(gpu, encoder, input.view(), writes);
        }
        self.encode_post(gpu, encoder, target_view, timer, &running);
    }

    /// The master effects that run this frame, first to last: one at strength 0 has
    /// no pass (the picture goes past it). Empty when none runs or one can't draw (a
    /// pipeline that went is a cut to the bare composite until the rebuild).
    fn post_running(&self, gpu: &GpuContext) -> Vec<(usize, &LayerPass)> {
        let post = || self.layer_passes.iter().enumerate().filter(|(_, p)| p.post.is_some());
        if !post().all(|(_, p)| gpu.pipeline_cache.contains_key(&p.pipeline_key)) {
            return Vec::new();
        }
        post().filter(|(_, p)| !p.bypass).collect()
    }

    /// The master effects in `running`, after the composite, which the caller rendered
    /// into the first one's `image`. Each renders the whole canvas into the picture
    /// the next running one reads, the last into `target_view`. A tick or update runs
    /// just before its own pass (it may read the one upstream). One timed span: GPU
    /// pass `post`.
    fn encode_post(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        timer: &mut Option<crate::gpu_timing::GpuTimer>,
        running: &[(usize, &LayerPass)],
    ) {
        let ticks_here = |i: usize| self.slot_sets.iter().position(|s| s.run && s.tick_pass == Some(i));
        let updates: usize = running
            .iter()
            .filter_map(|(_, p)| p.memory.filter(|&m| self.memories[m].run))
            .map(|m| self.update_passes(m))
            .sum();
        let ticks = running.iter().filter(|(i, _)| ticks_here(*i).is_some()).count();
        let softs: usize = running.iter().map(|(_, p)| self.soft_passes(p)).sum();
        let count = running.len() + updates + ticks + softs;
        let writes = timer.as_mut().and_then(|t| t.writes(crate::perf::GpuPass::Post));
        let span = |k: usize| span_writes(writes.as_ref(), k, count);
        let mut k = 0;
        for (n, &(i, lp)) in running.iter().enumerate() {
            // A master effect's soft image: the picture it reads is complete here.
            if let Some(s) = lp.soft.filter(|&s| self.softs[s].drawn) {
                k += self.encode_soft(gpu, encoder, s, writes.as_ref(), k, count);
            }
            if let Some(s) = ticks_here(i) {
                self.encode_tick(gpu, encoder, s, span(k));
                k += 1;
            }
            if let Some(m) = lp.memory.filter(|&m| self.memories[m].run) {
                k += self.encode_update(gpu, encoder, m, writes.as_ref(), k, count);
            }
            let out = running.get(n + 1).and_then(|(_, next)| next.image).map(|(o, _, _)| self.images[o].source());
            let (view, clear) = match &out {
                Some(o) => (o.view(), wgpu::Color::TRANSPARENT),
                None => (target_view, self.clear_color),
            };
            let mut pass = color_pass(encoder, "master effect pass", view, wgpu::LoadOp::Clear(clear), span(k));
            k += 1;
            let Some(pipeline) = gpu.pipeline_cache.get(&lp.pipeline_key) else { continue };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &lp.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Draw the passes `keep` admits into an open composite pass, each with its
    /// layer's blend when `blend` (the composite), else adding (a thumbnail).
    fn draw_passes(&self, gpu: &GpuContext, pass: &mut wgpu::RenderPass<'_>, blend: bool, keep: impl Fn(&LayerPass) -> bool) {
        // Avoid redundant pipeline switches when consecutive passes share one.
        let mut bound: Option<(&str, BlendMode)> = None;
        // Region passes shade only their mask's box (§2.4 output bounds);
        // the render pass starts with the full-target scissor.
        let (cw, ch) = (gpu.composite_width, gpu.composite_height);
        let full = [0, 0, cw, ch];
        let mut scissor = full;
        for lp in &self.layer_passes {
            if !lp.active || lp.opacity <= 0.0 || !keep(lp) {
                // Picked out this cycle (§5.2) — the pass stays in the plan
                // so re-picking is a flag flip, but it draws nothing. A
                // faded-out/muted layer likewise costs no GPU work.
                continue;
            }
            let rect = lp.scissor.map_or(full, |[x, y, w, h]| {
                let (x, y) = (x.min(cw), y.min(ch));
                [x, y, w.min(cw - x), h.min(ch - y)]
            });
            if rect[2] == 0 || rect[3] == 0 {
                // All-zero mask: nothing to light.
                continue;
            }
            let pipeline = match gpu.pipeline_cache.get(&lp.pipeline_key) {
                Some(p) => p,
                None => {
                    // Pipeline went missing (effect removed). Skip the
                    // pass; the previous frame's output stays on screen
                    // until the next plan rebuild.
                    continue;
                }
            };
            let mode = if blend { lp.blend } else { BlendMode::Add };
            if bound != Some((lp.pipeline_key.as_str(), mode)) {
                pass.set_pipeline(pipeline.composite(&gpu.device, mode));
                bound = Some((lp.pipeline_key.as_str(), mode));
            }
            if rect != scissor {
                pass.set_scissor_rect(rect[0], rect[1], rect[2], rect[3]);
                scissor = rect;
            }
            pass.set_bind_group(0, &lp.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// One chain stage's pass into the picture it renders this frame (`stage_out`).
    fn draw_stage(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        lp: &LayerPass,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let Some(output) = lp.stage_out.map(|o| self.images[o].source()) else { return };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        let mut pass = color_pass(encoder, "chain stage pass", output.view(), clear, timestamp_writes);
        // No pipeline (its effect went): transparent until the next rebuild.
        let Some(pipeline) = gpu.pipeline_cache.get(&lp.pipeline_key) else { return };
        let [x, y, w, h] = lp.scissor.unwrap_or([0, 0, gpu.composite_width, gpu.composite_height]);
        if w == 0 || h == 0 {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_scissor_rect(x, y, w, h);
        pass.set_bind_group(0, &lp.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Re-run the stages named in `ids` (plan order, upstream first) and submit.
    fn rerun_stages(&self, gpu: &GpuContext, ids: &[String]) {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("layer thumbnail stages") });
        for lp in self.layer_passes.iter().filter(|p| p.stage_out.is_some() && ids.contains(&p.layer_id)) {
            self.draw_stage(gpu, &mut encoder, lp, None);
        }
        gpu.queue.submit(std::iter::once(encoder.finish()));
    }

    /// [`Self::render_layer_alone`] with the effects named in `bypass` (ids of the
    /// layer's stages, or its own) switched off for this one picture, and the
    /// layer's fader at full: a deck tile's thumbnail shows its clip or generator,
    /// not the layer's FX stack. The plan is as it was on return: the pictures the
    /// bypassed stages hand on are redrawn with their effects back on, so neither
    /// leg ever shows the bypass.
    pub fn render_layer_raw(&mut self, gpu: &GpuContext, layer: &str, bypass: &[String]) -> Option<(wgpu::Texture, [u32; 4])> {
        let touched: Vec<(usize, LayerParamsGpu, bool, bool)> = self
            .layer_passes
            .iter()
            .filter(|p| p.post.is_none() && p.active && p.opacity > 0.0 && (p.layer_id == layer || bypass.contains(&p.layer_id)))
            .map(|p| (p.slot, self.uniforms.params(p.slot), p.layer_id == layer, bypass.contains(&p.layer_id)))
            .collect();
        for &(slot, was, own, off) in &touched {
            let mut now = was;
            if off {
                now.bypass = 1.0;
            }
            if own {
                now.opacity = 1.0;
            }
            self.uniforms.write(slot, bytemuck::bytes_of(&now));
        }
        let (lo, hi) = (touched.iter().map(|t| t.0).min()?, touched.iter().map(|t| t.0).max()?);
        self.uniforms.upload_slots(gpu, lo, hi);
        self.rerun_stages(gpu, bypass);
        let out = self.render_layer_alone(gpu, layer);
        for (slot, was, ..) in &touched {
            self.uniforms.write(*slot, bytemuck::bytes_of(was));
        }
        self.uniforms.upload_slots(gpu, lo, hi);
        self.rerun_stages(gpu, bypass);
        out
    }

    /// Render one layer's passes alone (as of the last tick) into a fresh
    /// composite-sized texture — the effect library's thumbnail. Returns the
    /// texture and the pixel rect `[x, y, w, h]` its passes cover, or `None`
    /// when the layer draws nothing right now (muted, faded, picked out,
    /// or not in this plan).
    pub fn render_layer_alone(
        &self,
        gpu: &GpuContext,
        layer: &str,
    ) -> Option<(wgpu::Texture, [u32; 4])> {
        let (cw, ch) = (gpu.composite_width, gpu.composite_height);
        let drawn: Vec<&LayerPass> = self
            .layer_passes
            .iter()
            .filter(|p| p.layer_id == layer && p.active && p.opacity > 0.0)
            .collect();
        if drawn.is_empty() {
            return None;
        }
        // Union of the passes' scissors; a full-canvas pass covers it all.
        let mut rect: Option<[u32; 4]> = None;
        for p in &drawn {
            let [x, y, w, h] = p.scissor.unwrap_or([0, 0, cw, ch]);
            let (x, y) = (x.min(cw), y.min(ch));
            let (x1, y1) = ((x + w).min(cw), (y + h).min(ch));
            rect = Some(match rect {
                None => [x, y, x1, y1],
                Some([a, b, c, d]) => [a.min(x), b.min(y), c.max(x1), d.max(y1)],
            });
        }
        let [x0, y0, x1, y1] = rect?;
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("layer thumbnail target"),
            size: wgpu::Extent3d {
                width: cw,
                height: ch,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::gpu::COMPOSITE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("layer thumbnail encoder"),
            });
        {
            let clear = wgpu::LoadOp::Clear(self.clear_color);
            let mut pass = color_pass(&mut encoder, "layer thumbnail pass", &view, clear, None);
            self.draw_passes(gpu, &mut pass, false, |p| p.layer_id == layer);
        }
        gpu.queue.submit(std::iter::once(encoder.finish()));
        Some((texture, [x0, y0, x1 - x0, y1 - y0]))
    }

}
