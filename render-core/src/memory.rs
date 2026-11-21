//! A layer's memory (shader-memory K1–K10): a picture its effect keeps between frames,
//! written by the effect's own `fn update(uv)` before `effect()` draws the wall. And
//! its slots (K12, [`Slots`]): 64 values its `fn tick(i)` writes before the updates,
//! another ping-pong pair.
//!
//! One ping-pong pair of `Rgba16Float` textures per (plan, layer), covering the
//! layer's box texel for texel at canvas resolution. The update pass reads the
//! front texture (last frame's picture) and renders into the back one, which then
//! becomes the front that `effect()` reads (K2). A plan builds two bind groups per
//! pass, one reading each texture, and swaps them in `tick` when the update runs
//! ([`crate::compositor::PassPlan`]).
//!
//! What clears it and what carries it is the plan's business (K9, K10): a rebuild
//! on the same leg hands the very pair on (`Carry::Replace`), the other leg never
//! shares it (`Carry::Mirror`), and a TAKE seeds design's memories from live's when
//! its ramp starts ([`crate::compositor::PassPlan::seed_memory_from`]).
//!
//! A memory whose effect calls `sample_feedback_blur` keeps a mip chain on both
//! textures ([`crate::mips`]): an update renders level 0, the levels below are remade
//! after every step, so a blurred read is always the picture the sharp one is.

use std::sync::{Arc, Mutex, MutexGuard};

use crate::gpu::{GpuContext, MEMORY_FORMAT, SLOTS_FORMAT, SLOT_COUNT};
use crate::mips::{frame_mip_levels, MipChain};

/// The texture pair and where it stands. Shared only between a plan and the one
/// replacing it on the same leg, like a clip stream.
pub struct Memory {
    textures: [wgpu::Texture; 2],
    /// Every level: what the passes bind.
    views: [wgpu::TextureView; 2],
    /// Each texture's levels, with `sample_feedback_blur` (`None`: one level, and
    /// `views` are the targets too).
    chains: Option<[MipChain; 2]>,
    /// The front texture's mips aren't its level 0's (a clear, a seed, a copy): they
    /// are remade the next frame the layer draws, update or not.
    pub mips_stale: bool,
    /// Which texture holds the latest picture.
    pub front: usize,
    /// Updates since the last clear: `feedback_age()`.
    pub age: u32,
    /// The operator's Clear, a TAKE's fresh start: both textures go to 0 the next
    /// time the layer draws.
    pub pending_clear: bool,
}

impl Memory {
    /// A fresh pair, zeroed (wgpu zero-initialises new textures), with a mip chain
    /// when `mips` (its effect calls `sample_feedback_blur`).
    pub fn new(gpu: &GpuContext, (w, h): (u32, u32), label: &str, mips: bool) -> Self {
        let size = wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 };
        let levels = if mips { frame_mip_levels(size.width, size.height) } else { 1 };
        let (textures, views) = texture_pair(gpu, &format!("memory [{label}]"), size, MEMORY_FORMAT, levels);
        let chains = mips.then(|| [0, 1].map(|k| MipChain::new(&gpu.device, &gpu.mips, &textures[k])));
        Self { textures, views, chains, mips_stale: false, front: 0, age: 0, pending_clear: false }
    }

    /// Texture `k` as the passes bind it (every level).
    pub fn view(&self, k: usize) -> &wgpu::TextureView {
        &self.views[k]
    }

    /// Texture `k` as an update renders into it: level 0.
    pub fn target(&self, k: usize) -> &wgpu::TextureView {
        self.chains.as_ref().map_or(&self.views[k], |c| c[k].base())
    }

    /// Texture `k`'s mip chain, when the memory keeps one.
    pub fn chain(&self, k: usize) -> Option<&MipChain> {
        self.chains.as_ref().map(|c| &c[k])
    }

    pub fn has_mips(&self) -> bool {
        self.chains.is_some()
    }

    pub fn texture(&self, k: usize) -> &wgpu::Texture {
        &self.textures[k]
    }

    pub fn size(&self) -> (u32, u32) {
        let s = self.textures[0].size();
        (s.width, s.height)
    }

    /// Both textures' bytes (perf-monitor's GPU-MB inventory): 8 bytes a texel, a
    /// third more with mips.
    pub fn gpu_bytes(&self) -> u64 {
        let (w, h) = self.size();
        let base = 2 * 8 * w as u64 * h as u64;
        if self.has_mips() { base * 4 / 3 } else { base }
    }

    /// Zero both textures now, in `encoder` (a clear is two tiny passes, only on the
    /// frame it lands).
    pub fn encode_clear(&mut self, encoder: &mut wgpu::CommandEncoder) {
        for k in 0..2 {
            drop(color_pass(encoder, "memory clear", self.target(k), wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), None));
        }
        self.pending_clear = false;
        self.mips_stale = true;
    }

    /// The operator's Clear, a TAKE's fresh start: zero on the next draw, age 0 now.
    pub fn request_clear(&mut self) {
        self.pending_clear = true;
        self.age = 0;
    }
}

/// How plans share a [`Memory`].
pub type SharedMemory = Arc<Mutex<Memory>>;

pub fn lock(m: &SharedMemory) -> MutexGuard<'_, Memory> {
    // A panic mid-encode leaves nothing half-written that matters here.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A layer's 64 slots (shader-memory K12, M2): what its `fn tick(i)` returned for each
/// slot, a 64×1 `Rgba32Float` ping-pong pair. The tick reads the front texture (last
/// frame's values, `slot(i)` inside `tick`) and renders into the other, which then
/// becomes the front every other pass reads (this frame's). A plan keeps each pass's
/// bind groups for both parities and swaps them when the front flips, like a memory's
/// (no copy: a blit between the tick and the composite cost the frame more than the
/// tick itself on the M2).
pub struct Slots {
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    state: Mutex<SlotsState>,
}

/// Where a [`Slots`] stands; the textures never change.
#[derive(Clone, Copy, Default)]
pub struct SlotsState {
    /// Which texture holds the latest values.
    pub front: usize,
    /// Ticks since the last clear: `slots_age()`.
    pub age: u32,
    /// The operator's Clear, a TAKE's fresh start: the slots go to 0 the next time
    /// the layer draws.
    pub pending_clear: bool,
}

impl SlotsState {
    /// As [`Memory::request_clear`].
    pub fn request_clear(&mut self) {
        self.pending_clear = true;
        self.age = 0;
    }
}

impl Slots {
    /// A fresh pair, zeroed (wgpu zero-initialises new textures).
    pub fn new(gpu: &GpuContext, label: &str) -> Self {
        let (textures, views) = texture_pair(gpu, &format!("slots [{label}]"), SLOTS_EXTENT, SLOTS_FORMAT, 1);
        Self { textures, views, state: Mutex::new(SlotsState::default()) }
    }

    pub fn view(&self, k: usize) -> &wgpu::TextureView {
        &self.views[k]
    }

    pub fn state(&self) -> MutexGuard<'_, SlotsState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Both textures' bytes (perf-monitor's GPU-MB inventory).
    pub fn gpu_bytes(&self) -> u64 {
        2 * 16 * SLOT_COUNT as u64
    }

    /// Zero both textures now, in `encoder` (two tiny passes, only on the frame a
    /// clear lands).
    pub fn encode_clear(&self, encoder: &mut wgpu::CommandEncoder) {
        clear_pair(encoder, "slots clear", &self.views);
        self.state().pending_clear = false;
    }

    /// One tick (K12): `fs_tick` over the 64 slots into texture `target`, through
    /// `bind_group` (which must bind the other one: last frame's values).
    /// `timestamp_writes` place the pass in a timed span.
    pub fn encode_tick(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: usize,
        pipeline: &wgpu::RenderPipeline,
        bind_group: &wgpu::BindGroup,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        // Every texel is drawn: nothing to load.
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        let mut pass = color_pass(encoder, "slots tick", &self.views[target], clear, timestamp_writes);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// TAKE (K10): `other`'s latest values into this one's front, with its age.
    pub fn encode_copy_from(&self, encoder: &mut wgpu::CommandEncoder, other: &Slots) {
        let theirs = *other.state();
        let mut mine = self.state();
        encoder.copy_texture_to_texture(
            other.textures[theirs.front].as_image_copy(),
            self.textures[mine.front].as_image_copy(),
            SLOTS_EXTENT,
        );
        mine.age = theirs.age;
        mine.pending_clear = theirs.pending_clear;
    }

    /// The 64 latest values, read back (blocking: tests and offscreen tools).
    pub fn read_back(&self, gpu: &GpuContext) -> Vec<[f32; 4]> {
        let row = 16 * SLOT_COUNT; // 1024: already `COPY_BYTES_PER_ROW_ALIGNMENT`-aligned
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slots readback"),
            size: row as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("slots readback") });
        encoder.copy_texture_to_buffer(
            self.textures[self.state().front].as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(1) },
            },
            SLOTS_EXTENT,
        );
        gpu.queue.submit(Some(encoder.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let bytes = buf.slice(..).get_mapped_range().expect("buffer is mapped").to_vec();
        bytes
            .chunks_exact(16)
            .map(|t| std::array::from_fn(|c| f32::from_le_bytes([t[4 * c], t[4 * c + 1], t[4 * c + 2], t[4 * c + 3]])))
            .collect()
    }
}

const SLOTS_EXTENT: wgpu::Extent3d = wgpu::Extent3d { width: SLOT_COUNT, height: 1, depth_or_array_layers: 1 };

/// Two zeroed textures of one size and format (`<label> 0`, `<label> 1`), `levels`
/// mip levels each, and their views: a memory's or slots' ping-pong pair.
fn texture_pair(
    gpu: &GpuContext,
    label: &str,
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
    levels: u32,
) -> ([wgpu::Texture; 2], [wgpu::TextureView; 2]) {
    let textures = [0, 1].map(|k| {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{label} {k}")),
            size,
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    });
    let views = [0, 1].map(|k| textures[k].create_view(&wgpu::TextureViewDescriptor::default()));
    (textures, views)
}

/// Both textures of a pair to 0, two empty passes.
fn clear_pair(encoder: &mut wgpu::CommandEncoder, label: &str, views: &[wgpu::TextureView; 2]) {
    for view in views {
        drop(color_pass(encoder, label, view, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), None));
    }
}

/// A render pass into one colour target, stored: what every engine pass on a memory,
/// slots, stage output or composite is.
pub(crate) fn color_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        multiview_mask: None,
        timestamp_writes,
    })
}

/// How plans share a [`Slots`] (a same-leg rebuild hands it on, K9).
pub type SharedSlots = Arc<Slots>;

/// The memory's rect in canvas pixels `[x0, y0, x1, y1]` (max-exclusive) for a layer
/// box in uv: the box's pixels plus one memory texel each way (K4's pad, for the
/// linear tap at its edge), clamped to the canvas, then grown at the far edge to a
/// whole number of memory texels of `div` canvas pixels (K13's scale: 1, 2 or 4), so
/// a texel is exactly `div` pixels and `feedback_texel()` is exact. That growth may
/// pass the canvas's far edge by under `div` pixels. `None` when it covers nothing.
pub fn memory_rect(box_uv: [f32; 4], (cw, ch): (u32, u32), div: u32) -> Option<[u32; 4]> {
    let pad = div.max(1) as f32;
    let axis = |lo: f32, hi: f32, px: u32| {
        let a = ((lo * px as f32).floor() - pad).clamp(0.0, px as f32) as u32;
        let b = ((hi * px as f32).ceil() + pad).clamp(0.0, px as f32) as u32;
        (a, b)
    };
    let (x0, x1) = axis(box_uv[0], box_uv[2], cw);
    let (y0, y1) = axis(box_uv[1], box_uv[3], ch);
    let grow = |a: u32, b: u32| a + (b - a).div_ceil(div.max(1)) * div.max(1);
    (x1 > x0 && y1 > y0).then(|| [x0, y0, grow(x0, x1), grow(y0, y1)])
}

/// The memory texture's size for `rect` at `div` canvas pixels a texel.
pub fn memory_size(rect: [u32; 4], div: u32) -> (u32, u32) {
    let div = div.max(1);
    (((rect[2] - rect[0]) / div).max(1), ((rect[3] - rect[1]) / div).max(1))
}

/// A canvas pixel rect `[x, y, w, h]` (a region's scissor, padded a pixel) inside the
/// memory at `rect`, in the memory's own texels at `div` canvas pixels a texel: every
/// texel it touches, and at reduced scale one texel more each way (the rect's pad and
/// whole-texel growth are a memory texel, wider than the scissor's pixel), clamped to
/// the memory. Zero-area when they don't meet.
pub fn scissor_in(rect: [u32; 4], [x, y, w, h]: [u32; 4], div: u32) -> [u32; 4] {
    let div = div.max(1);
    let x0 = x.clamp(rect[0], rect[2]);
    let y0 = y.clamp(rect[1], rect[3]);
    let x1 = (x + w).clamp(rect[0], rect[2]);
    let y1 = (y + h).clamp(rect[1], rect[3]);
    let (tx0, ty0) = ((x0 - rect[0]) / div, (y0 - rect[1]) / div);
    if x1 == x0 || y1 == y0 {
        return [tx0, ty0, 0, 0];
    }
    let (tx1, ty1) = ((x1 - rect[0]).div_ceil(div), (y1 - rect[1]).div_ceil(div));
    if div == 1 {
        return [tx0, ty0, tx1 - tx0, ty1 - ty0];
    }
    let (mw, mh) = memory_size(rect, div);
    let (tx0, ty0) = (tx0.saturating_sub(1), ty0.saturating_sub(1));
    let (tx1, ty1) = ((tx1 + 1).min(mw), (ty1 + 1).min(mh));
    [tx0, ty0, tx1 - tx0, ty1 - ty0]
}

/// The memory rect back in uv: what `LayerParams.layer_box` carries, so a memory
/// texel lands on exactly one composite pixel.
pub fn rect_uv(rect: [u32; 4], (cw, ch): (u32, u32)) -> [f32; 4] {
    [
        rect[0] as f32 / cw as f32,
        rect[1] as f32 / ch as f32,
        rect[2] as f32 / cw as f32,
        rect[3] as f32 / ch as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rect_pads_a_texel_and_clamps_to_the_canvas() {
        assert_eq!(memory_rect([0.25, 0.5, 0.5, 0.75], (100, 100), 1), Some([24, 49, 51, 76]));
        assert_eq!(memory_rect([-0.2, -0.1, 1.3, 1.0], (100, 50), 1), Some([0, 0, 100, 50]));
        assert_eq!(memory_rect([1.2, 0.0, 1.5, 1.0], (100, 50), 1), None);
        let rect = [10, 20, 60, 70];
        assert_eq!(scissor_in(rect, [0, 0, 30, 30], 1), [0, 0, 20, 10]);
        assert_eq!(scissor_in(rect, [80, 0, 10, 10], 1)[2], 0);
        assert_eq!(rect_uv([0, 0, 50, 25], (100, 50)), [0.0, 0.0, 0.5, 0.5]);
    }

    /// K13: at ½ / ¼ scale the pad is one memory texel and the rect a whole number of
    /// texels (growing past the canvas edge if it must); a scissor covers every
    /// texel its pixels touch and one more each way, so the pad is written.
    #[test]
    fn a_scaled_rect_is_whole_texels() {
        assert_eq!(memory_rect([0.25, 0.5, 0.5, 0.75], (100, 100), 2), Some([23, 48, 53, 78]));
        assert_eq!(memory_size([23, 48, 53, 78], 2), (15, 15));
        // A canvas layer on an odd canvas: 101 px → 26 texels of 4, 3 px past the edge.
        let rect = memory_rect([0.0, 0.0, 1.0, 1.0], (101, 64), 4).unwrap();
        assert_eq!(rect, [0, 0, 104, 64]);
        assert_eq!(memory_size(rect, 4), (26, 16));
        assert_eq!(scissor_in(rect, [0, 0, 101, 64], 4), [0, 0, 26, 16]);
        // A texel more each way, within the memory (10 × 10 texels).
        assert_eq!(scissor_in([10, 20, 30, 40], [15, 25, 4, 1], 2), [1, 1, 5, 3]);
        assert_eq!(scissor_in([10, 20, 30, 40], [11, 21, 4, 1], 2), [0, 0, 4, 2]);
        assert_eq!(scissor_in([10, 20, 30, 40], [80, 0, 10, 10], 2)[2], 0);
    }
}
