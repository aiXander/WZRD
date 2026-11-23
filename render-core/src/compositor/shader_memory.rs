//! The state an effect keeps between frames, per layer of a plan (shader-memory):
//! integrated dials (D1), memory (K1–K13), slots (K12) and bakes (P1–P3).

use super::*;

/// A layer whose bake was refused (P2: its `fn prepare` over [`crate::prepare::REFUSE_MS`]
/// of GPU on the layer's box). `layer` is the engine id: a layer's or a stage's.
/// `dark`: it has nothing to draw; else it keeps the bake it showed before (an edit).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BakeRefusal {
    pub layer: String,
    pub effect: String,
    pub ms: f64,
    pub limit_ms: f64,
    pub dark: bool,
    pub why: String,
}

impl Integrator {
    /// Carries the integral of the same layer + effect + dial on the same clock from the
    /// plan this one follows ([`Carry::Replace`], and [`Carry::Mirror`]: pull and the
    /// rebuild after TAKE copy it with the transport). Anything else starts over: at 0
    /// when there is a plan to follow (a show running), at the closed form when not.
    pub(super) fn new(layer_id: &str, effect: &str, param: &str, how: Integrate, prev: Option<&PassPlan>) -> Self {
        let carried = prev
            .and_then(|p| {
                p.integrators.iter().find(|i| i.layer_id == layer_id && i.effect == effect && i.param == param)
            })
            .filter(|i| i.how.clock == how.clock);
        Self {
            layer_id: layer_id.to_string(),
            param: param.to_string(),
            effect: effect.to_string(),
            how,
            acc: carried.map_or(0.0, |i| i.acc),
            last: carried.and_then(|i| i.last),
            from_zero: carried.map_or(prev.is_some(), |i| i.from_zero),
        }
    }

    pub(super) fn clock(&self, ctx: &FrameContext) -> f64 {
        match self.how.clock {
            IntegrateClock::Seconds => ctx.elapsed_sec as f64,
            IntegrateClock::Bars => ctx.bar_time() as f64,
        }
    }

    pub(super) fn step(&mut self, value: f64, clock: f64) {
        match self.last {
            None => self.acc = if self.from_zero { 0.0 } else { value * clock },
            Some(last) => self.acc += value * (clock - last),
        }
        self.last = Some(clock);
    }

    /// What `i_param` reads: modulo `wrap` when the dial declares one.
    pub(super) fn shader_value(&self) -> f32 {
        match self.how.wrap {
            Some(w) => self.acc.rem_euclid(w) as f32,
            None => self.acc as f32,
        }
    }
}

impl LayerMemory {
    /// Render passes the mips take after each update step (`sample_feedback_blur`).
    pub(super) fn mip_passes(&self) -> usize {
        let (w, h) = memory::memory_size(self.rect, self.shape.divisor());
        if self.mips { crate::mips::frame_mip_levels(w, h) as usize - 1 } else { 0 }
    }

    pub(super) fn same_memory(&self, other: &LayerMemory) -> bool {
        self.layer_id == other.layer_id
            && self.effect == other.effect
            && self.shape == other.shape
            && self.mips == other.mips
            && self.rect == other.rect
            && self.canvas == other.canvas
    }
}

impl LayerSlots {
    pub(super) fn same_slots(&self, layer_id: &str, effect: &str) -> bool {
        self.layer_id == layer_id && self.effect == effect
    }
}

impl LayerBake {
    /// Takes `want` once it has landed. True when `shown` changed (rebind the passes).
    fn adopt(&mut self) -> bool {
        if self.want.is_done() && !self.shown.as_ref().is_some_and(|s| Arc::ptr_eq(s, &self.want)) {
            self.shown = Some(Arc::clone(&self.want));
            return true;
        }
        false
    }
}

/// A memory's front texture, read back (blocking, at most [`READBACK_TIMEOUT`]; no
/// texels past it): `(width, height, texels)`.
fn read_memory(gpu: &GpuContext, mem: &Memory) -> (u32, u32, Vec<[f32; 4]>) {
    let (w, h) = mem.size();
    let row = (w as usize * 8).div_ceil(256) * 256;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("memory readback"),
        size: (row * h as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("memory readback") });
    encoder.copy_texture_to_buffer(
        mem.texture(mem.front).as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row as u32), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let mapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = std::sync::Arc::clone(&mapped);
    slice.map_async(wgpu::MapMode::Read, move |r| flag.store(r.is_ok(), std::sync::atomic::Ordering::Release));
    let waited = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(READBACK_TIMEOUT) });
    if !waited.is_ok_and(|s| s.wait_finished()) || !mapped.load(std::sync::atomic::Ordering::Acquire) {
        log::warn!("memory readback: the GPU didn't finish within {} ms — no texels", READBACK_TIMEOUT.as_millis());
        return (w, h, Vec::new());
    }
    let bytes = slice.get_mapped_range().expect("buffer is mapped").to_vec();
    buffer.unmap();
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h as usize {
        for t in bytes[y * row..y * row + w as usize * 8].chunks_exact(8) {
            texels.push(std::array::from_fn(|c| half::f16::from_le_bytes([t[2 * c], t[2 * c + 1]]).to_f32()));
        }
    }
    (w, h, texels)
}

/// The longest [`read_memory`] waits on the GPU (robustness audit #4: no wait without a
/// limit). Longer than the probe's cap: it reads after a whole offscreen render, never
/// on the live loop.
const READBACK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// K8: the most transport time one frame's memory update may step (a hitch, a seek).
pub(super) const MAX_MEMORY_DT: f64 = 1.0 / 15.0;

impl PassPlan {
    /// Every pass of one bake, rebound.
    pub(super) fn rebind_bake(&mut self, gpu: &GpuContext, b: usize) {
        for k in 0..self.layer_passes.len() {
            if self.layer_passes[k].bake == Some(b) {
                self.rebind(gpu, k);
            }
        }
    }

    /// shader-memory P2/P3, at the top of every tick: a surface that moved since the
    /// bakes were keyed re-keys them (the old result keeps drawing), and a bake that
    /// has landed is taken (its passes rebound). A layer still without one doesn't draw
    /// (`tick` holds its fader at 0) and a new layer's fade-in waits for it.
    pub(super) fn tick_bakes(&mut self, gpu: &GpuContext) {
        if self.bakes.is_empty() {
            return;
        }
        let version = gpu.bake_surface_version();
        for b in 0..self.bakes.len() {
            let lb = &mut self.bakes[b];
            if lb.key.surface != version {
                lb.key.surface = version;
                let pipeline = lb.want.pipeline().clone();
                lb.want = gpu.bakes.get_or_make(gpu, lb.key.clone(), &pipeline, lb.identity, &lb.label);
            }
            if lb.adopt() {
                self.rebind_bake(gpu, b);
            }
        }
    }

    /// [`Self::tick_bakes`] outside a frame, retiring plans included (`--still` blocks
    /// on the bakes between two of these).
    pub fn refresh_bakes(&mut self, gpu: &GpuContext) {
        self.tick_bakes(gpu);
        for r in &mut self.retiring {
            r.plan.refresh_bakes(gpu);
        }
    }

    /// This plan's layers whose bake was refused (P2), for the `bakes` telemetry: the
    /// operator sees why a layer stays dark instead of a log line.
    pub fn bake_refusals(&self) -> Vec<BakeRefusal> {
        self.bakes
            .iter()
            .filter_map(|b| {
                let why = b.want.refused()?;
                Some(BakeRefusal {
                    layer: b.layer_id.clone(),
                    effect: b.effect.clone(),
                    ms: b.want.refused_ms().unwrap_or(0.0).round(),
                    limit_ms: crate::prepare::REFUSE_MS,
                    dark: b.shown.is_none(),
                    why,
                })
            })
            .collect()
    }

    /// Memory `m`'s textures, made (zeroed) and bound to its passes if it has none yet:
    /// on its layer's first drawn frame, or when a TAKE seeds it.
    fn ensure_memory(&mut self, gpu: &GpuContext, m: usize) -> SharedMemory {
        if let Some(mem) = &self.memories[m].memory {
            return Arc::clone(mem);
        }
        let lm = &mut self.memories[m];
        let size = memory::memory_size(lm.rect, lm.shape.divisor());
        let mem: SharedMemory = Arc::new(Mutex::new(Memory::new(gpu, size, &lm.layer_id, lm.mips)));
        lm.memory = Some(Arc::clone(&mem));
        lm.bound_front = 0;
        self.rebind_memory(gpu, m);
        mem
    }

    /// Every pass of one memory, rebound.
    fn rebind_memory(&mut self, gpu: &GpuContext, m: usize) {
        for k in 0..self.layer_passes.len() {
            if self.layer_passes[k].memory == Some(m) {
                self.rebind(gpu, k);
            }
        }
    }

    /// shader-memory K8/K10, once per tick after the draw flags: which memories draw
    /// and update this frame. A memory is made on its layer's first drawn frame; an
    /// update runs only when the layer draws, the leg renders and `dt` > 0 (a paused
    /// memory stays exactly as it is). Running flips the front texture, so the passes'
    /// two bind groups swap: the update reads last frame's, `effect()` this frame's.
    pub(super) fn tick_memories(&mut self, gpu: &GpuContext, upload: bool) {
        for m in 0..self.memories.len() {
            let stages_only = self.stages_only;
            let drawn = self.layer_passes.iter().any(|p| {
                p.memory == Some(m) && p.active && p.opacity > 0.0 && !p.bypass && (p.stage.is_some() || !stages_only)
            });
            let lm = &mut self.memories[m];
            lm.drawn = drawn;
            lm.run = false;
            if !drawn || !upload {
                continue;
            }
            let shared = self.ensure_memory(gpu, m);
            let lm = &mut self.memories[m];
            let mut mem = memory::lock(&shared);
            if mem.pending_clear {
                mem.age = 0;
            }
            // K13: `steps` updates back to back, each flipping the pair.
            let steps = lm.shape.steps.max(1);
            if self.dt > 0.0 {
                mem.front ^= (steps & 1) as usize;
                lm.run = true;
            }
            lm.age = mem.age;
            if lm.run {
                lm.age = mem.age.saturating_add(steps - 1);
                mem.age = mem.age.saturating_add(steps);
            }
            let front = mem.front;
            drop(mem);
            if lm.bound_front != front {
                lm.bound_front = front;
                for pass in self.layer_passes.iter_mut().filter(|p| p.memory == Some(m)) {
                    if let Some(read) = pass.memory_read.as_mut() {
                        std::mem::swap(&mut pass.bind_group, read);
                    }
                    if let Some((main, Some(read))) = pass.slots_alt.as_mut() {
                        std::mem::swap(main, read);
                    }
                }
            }
        }
    }

    /// shader-memory K12 (K8/K10 as for memory), once per tick after the draw flags:
    /// which slots tick this frame, and through which pass. A tick runs only when the
    /// layer draws, the leg renders and `dt` > 0 (paused slots hold), once per layer
    /// per frame (not per step), with the LayerParams of its first drawing region.
    pub(super) fn tick_slots(&mut self, upload: bool) {
        let stages_only = self.stages_only;
        for k in 0..self.slot_sets.len() {
            let tick_pass = (0..self.layer_passes.len())
                .filter(|&i| {
                    let p = &self.layer_passes[i];
                    p.slots == Some(k) && p.active && p.opacity > 0.0 && !p.bypass && (p.stage.is_some() || !stages_only)
                })
                .min_by_key(|&i| self.layer_passes[i].identity.region_index);
            let ls = &mut self.slot_sets[k];
            ls.drawn = tick_pass.is_some() && upload;
            ls.run = ls.drawn && self.dt > 0.0;
            ls.tick_pass = tick_pass;
            let mut st = ls.slots.state();
            if st.pending_clear {
                st.age = 0;
            }
            if ls.run {
                ls.age = st.age;
                st.age = st.age.saturating_add(1);
                // The tick renders into the other texture, which becomes the front.
                st.front ^= 1;
            } else {
                ls.age = st.age.saturating_sub(1);
            }
            let front = st.front;
            drop(st);
            // The passes' bind groups follow the front; the alternates (the old front)
            // are what the tick reads through.
            if ls.bound_front != front {
                ls.bound_front = front;
                for pass in self.layer_passes.iter_mut().filter(|p| p.slots == Some(k)) {
                    if let Some((main, read)) = pass.slots_alt.as_mut() {
                        std::mem::swap(&mut pass.bind_group, main);
                        if let (Some(a), Some(b)) = (pass.memory_read.as_mut(), read.as_mut()) {
                            std::mem::swap(a, b);
                        }
                    }
                }
            }
        }
    }

    /// `layer.clearMemory` (M1c): the layer's memory, and its stages', go to 0 the
    /// next frame it draws, and `feedback_age()` reads 0; its slots too (K12,
    /// `slots_age()` 0). False when the layer keeps neither memory nor slots on this
    /// plan.
    pub fn clear_memory(&mut self, layer: &str) -> bool {
        let stages: Vec<&str> = self
            .scene
            .layers
            .iter()
            .filter(|l| l.id == layer)
            .flat_map(|l| l.stages.iter().map(|s| s.id.as_str()))
            .collect();
        let mut found = false;
        for lm in self.memories.iter().filter(|m| m.layer_id == layer || stages.contains(&m.layer_id.as_str())) {
            found = true;
            if let Some(mem) = &lm.memory {
                memory::lock(mem).request_clear();
            }
        }
        for ls in self.slot_sets.iter().filter(|s| s.layer_id == layer || stages.contains(&s.layer_id.as_str())) {
            found = true;
            ls.slots.state().request_clear();
        }
        found
    }

    /// A TAKE starts (shader-memory K10): this design plan is about to become live.
    /// Each memory starts from what live holds for the same layer, effect and box, and
    /// from 0 otherwise, so the wall never shows the draft's memory: a TAKE of a dial
    /// tweak continues the trails on the wall, a new layer grows from empty there.
    /// Done when the ramp starts rather than when it ends, so the crossfade itself
    /// already shows it and nothing pops when it completes.
    pub fn seed_memory_from(&mut self, gpu: &GpuContext, live: &PassPlan) {
        let mut encoder = None;
        for m in 0..self.memories.len() {
            let source = live
                .memories
                .iter()
                .find(|l| l.same_memory(&self.memories[m]))
                .and_then(|l| l.memory.clone());
            let Some(source) = source else {
                if let Some(mem) = &self.memories[m].memory {
                    memory::lock(mem).request_clear();
                }
                continue;
            };
            let target = self.ensure_memory(gpu, m);
            let (src, mut dst) = (memory::lock(&source), memory::lock(&target));
            let encoder = encoder.get_or_insert_with(|| {
                gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("memory seed (TAKE)") })
            });
            let (w, h) = dst.size();
            encoder.copy_texture_to_texture(
                src.texture(src.front).as_image_copy(),
                dst.texture(dst.front).as_image_copy(),
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            dst.age = src.age;
            dst.pending_clear = src.pending_clear;
            dst.mips_stale = true;
        }
        // K12: slots copy K10's rule unchanged.
        for ls in &self.slot_sets {
            let source = live.slot_sets.iter().find(|l| l.same_slots(&ls.layer_id, &ls.effect));
            let Some(source) = source else {
                ls.slots.state().request_clear();
                continue;
            };
            if Arc::ptr_eq(&source.slots, &ls.slots) {
                continue;
            }
            let encoder = encoder.get_or_insert_with(|| {
                gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("memory seed (TAKE)") })
            });
            ls.slots.encode_copy_from(encoder, &source.slots);
        }
        if let Some(encoder) = encoder {
            gpu.queue.submit([encoder.finish()]);
        }
    }

    /// A retiring plan (`begin_clip_fades`) was built `Carry::Replace` from the plan
    /// both it and `keeper` follow, so it holds the very memories and slots `keeper`
    /// carried: a layer that left its stages keeps the ones the new chain still runs.
    /// Two plans ticking one pair flip its front twice a frame, and an update then
    /// renders into the texture its own bind group reads (fatal wgpu validation).
    /// This plan gets a copy of each one it shares (front texture + age, one copy
    /// now), so the old chain fades out from where it was and `keeper`'s carries on.
    pub(super) fn own_state_apart_from(&mut self, gpu: &GpuContext, keeper: &PassPlan) {
        let shared_memory = |mem: &SharedMemory| keeper.memories.iter().any(|k| k.memory.as_ref().is_some_and(|km| Arc::ptr_eq(km, mem)));
        let shared_slots = |sl: &SharedSlots| keeper.slot_sets.iter().any(|k| Arc::ptr_eq(&k.slots, sl));
        let mut encoder = None;
        for m in 0..self.memories.len() {
            let Some(source) = self.memories[m].memory.clone().filter(|mem| shared_memory(mem)) else { continue };
            let src = memory::lock(&source);
            let mut own = Memory::new(gpu, src.size(), &self.memories[m].layer_id, src.has_mips());
            own.mips_stale = true;
            let (w, h) = src.size();
            encoder
                .get_or_insert_with(|| gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("memory copy (retiring)") }))
                .copy_texture_to_texture(
                    src.texture(src.front).as_image_copy(),
                    own.texture(own.front).as_image_copy(),
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
            own.age = src.age;
            own.pending_clear = src.pending_clear;
            drop(src);
            let lm = &mut self.memories[m];
            lm.bound_front = own.front;
            lm.memory = Some(Arc::new(Mutex::new(own)));
            self.rebind_memory(gpu, m);
        }
        for s in 0..self.slot_sets.len() {
            if !shared_slots(&self.slot_sets[s].slots) {
                continue;
            }
            let own = Slots::new(gpu, &self.slot_sets[s].layer_id);
            let encoder = encoder.get_or_insert_with(|| {
                gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("memory copy (retiring)") })
            });
            own.encode_copy_from(encoder, &self.slot_sets[s].slots);
            let ls = &mut self.slot_sets[s];
            ls.bound_front = own.state().front;
            ls.slots = Arc::new(own);
            for k in 0..self.layer_passes.len() {
                if self.layer_passes[k].slots == Some(s) {
                    self.rebind(gpu, k);
                }
            }
        }
        if let Some(encoder) = encoder {
            gpu.queue.submit([encoder.finish()]);
        }
    }

    /// The layers (and stages) of this plan that keep a memory, in plan order.
    pub fn memory_layers(&self) -> impl Iterator<Item = &str> {
        self.memories.iter().map(|m| m.layer_id.as_str())
    }

    /// The layers (and stages) of this plan that keep slots (K12), in plan order.
    pub fn slot_layers(&self) -> impl Iterator<Item = &str> {
        self.slot_sets.iter().map(|s| s.layer_id.as_str())
    }

    /// One layer's 64 slot values, read back (blocking: tests and offscreen tools).
    pub fn slot_values(&self, gpu: &GpuContext, layer: &str) -> Option<Vec<[f32; 4]>> {
        Some(self.slot_sets.iter().find(|s| s.layer_id == layer)?.slots.read_back(gpu))
    }

    /// Perf-monitor's GPU-MB inventory: this plan's memory, slot and soft-image textures.
    pub fn memory_gpu_bytes(&self) -> u64 {
        let own: u64 = self.memories.iter().filter_map(|m| m.memory.as_ref()).map(|m| memory::lock(m).gpu_bytes()).sum::<u64>()
            + self.slot_sets.iter().map(|s| s.slots.gpu_bytes()).sum::<u64>()
            + self.softs.iter().map(|s| s.soft.gpu_bytes()).sum::<u64>();
        own + self.retiring.iter().map(|r| r.plan.memory_gpu_bytes()).sum::<u64>()
    }

    /// Each drawn memory's front picture, read back (blocking: offscreen tools only):
    /// `(layer id, layer box in uv, per-channel mean, per-channel max of |v|)`.
    pub fn read_memories(&self, gpu: &GpuContext) -> Vec<(String, [f32; 4], [f32; 4], [f32; 4])> {
        let mut out = Vec::new();
        for lm in &self.memories {
            let texels = lm.memory.as_ref().map(|m| read_memory(gpu, &memory::lock(m)).2).unwrap_or_default();
            let (mut sum, mut max) = ([0f64; 4], [0f32; 4]);
            for t in &texels {
                for c in 0..4 {
                    sum[c] += t[c] as f64;
                    max[c] = max[c].max(t[c].abs());
                }
            }
            let n = (texels.len() as f64).max(1.0);
            let mean = sum.map(|v| (v / n) as f32);
            out.push((lm.layer_id.clone(), lm.box_uv, mean, max));
        }
        out
    }

    /// One layer's memory texels, row-major in memory pixels (tests).
    #[cfg(test)]
    pub(super) fn memory_texels(&self, gpu: &GpuContext, layer: &str) -> Option<(u32, u32, Vec<[f32; 4]>)> {
        let lm = self.memories.iter().find(|m| m.layer_id == layer)?;
        Some(read_memory(gpu, &memory::lock(lm.memory.as_ref()?)))
    }

}
