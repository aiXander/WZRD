//! A layer's memory (shader-memory K1–K10): a picture its effect keeps between frames,
//! written by the effect's own `fn update(uv)` before `effect()` draws the wall.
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

use std::sync::{Arc, Mutex, MutexGuard};

use crate::gpu::{GpuContext, MEMORY_FORMAT};

/// The texture pair and where it stands. Shared only between a plan and the one
/// replacing it on the same leg, like a clip stream.
pub struct Memory {
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    /// Which texture holds the latest picture.
    pub front: usize,
    /// Updates since the last clear: `feedback_age()`.
    pub age: u32,
    /// The operator's Clear, a TAKE's fresh start: both textures go to 0 the next
    /// time the layer draws.
    pub pending_clear: bool,
}

impl Memory {
    /// A fresh pair, zeroed (wgpu zero-initialises new textures).
    pub fn new(gpu: &GpuContext, (w, h): (u32, u32), label: &str) -> Self {
        let make = |k: usize| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("memory [{label}] {k}")),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: MEMORY_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let textures = [make(0), make(1)];
        let views = [
            textures[0].create_view(&wgpu::TextureViewDescriptor::default()),
            textures[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        Self { textures, views, front: 0, age: 0, pending_clear: false }
    }

    pub fn view(&self, k: usize) -> &wgpu::TextureView {
        &self.views[k]
    }

    pub fn texture(&self, k: usize) -> &wgpu::Texture {
        &self.textures[k]
    }

    pub fn size(&self) -> (u32, u32) {
        let s = self.textures[0].size();
        (s.width, s.height)
    }

    /// Both textures' bytes (perf-monitor's GPU-MB inventory): 8 bytes a texel.
    pub fn gpu_bytes(&self) -> u64 {
        let (w, h) = self.size();
        2 * 8 * w as u64 * h as u64
    }

    /// Zero both textures now, in `encoder` (a clear is two tiny passes, only on the
    /// frame it lands).
    pub fn encode_clear(&mut self, encoder: &mut wgpu::CommandEncoder) {
        for view in &self.views {
            drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("memory clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                multiview_mask: None,
                timestamp_writes: None,
            }));
        }
        self.pending_clear = false;
    }
}

/// How plans share a [`Memory`].
pub type SharedMemory = Arc<Mutex<Memory>>;

pub fn lock(m: &SharedMemory) -> MutexGuard<'_, Memory> {
    // A panic mid-encode leaves nothing half-written that matters here.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The memory's rect in canvas pixels `[x0, y0, x1, y1]` (max-exclusive) for a layer
/// box in uv: the box's pixels plus one texel each way (K4's pad, for the linear tap
/// at its edge), clamped to the canvas. `None` when it covers nothing.
pub fn memory_rect(box_uv: [f32; 4], (cw, ch): (u32, u32)) -> Option<[u32; 4]> {
    let axis = |lo: f32, hi: f32, px: u32| {
        let a = ((lo * px as f32).floor() - 1.0).clamp(0.0, px as f32) as u32;
        let b = ((hi * px as f32).ceil() + 1.0).clamp(0.0, px as f32) as u32;
        (a, b)
    };
    let (x0, x1) = axis(box_uv[0], box_uv[2], cw);
    let (y0, y1) = axis(box_uv[1], box_uv[3], ch);
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
}

/// A canvas pixel rect `[x, y, w, h]` (a region's scissor) inside the memory at
/// `rect`, in the memory's own pixels; zero-area when they don't meet.
pub fn scissor_in(rect: [u32; 4], [x, y, w, h]: [u32; 4]) -> [u32; 4] {
    let x0 = x.clamp(rect[0], rect[2]);
    let y0 = y.clamp(rect[1], rect[3]);
    let x1 = (x + w).clamp(rect[0], rect[2]);
    let y1 = (y + h).clamp(rect[1], rect[3]);
    [x0 - rect[0], y0 - rect[1], x1 - x0, y1 - y0]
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
        assert_eq!(memory_rect([0.25, 0.5, 0.5, 0.75], (100, 100)), Some([24, 49, 51, 76]));
        assert_eq!(memory_rect([-0.2, -0.1, 1.3, 1.0], (100, 50)), Some([0, 0, 100, 50]));
        assert_eq!(memory_rect([1.2, 0.0, 1.5, 1.0], (100, 50)), None);
        let rect = [10, 20, 60, 70];
        assert_eq!(scissor_in(rect, [0, 0, 30, 30]), [0, 0, 20, 10]);
        assert_eq!(scissor_in(rect, [80, 0, 10, 10])[2], 0);
        assert_eq!(rect_uv([0, 0, 50, 25], (100, 50)), [0.0, 0.0, 0.5, 0.5]);
    }
}
