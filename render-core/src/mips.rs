//! Mip chains the engine renders: each level halves the one above with the binomial
//! `[1 3 3 1] / 8` kernel (`prepare_mips.wgsl`, the surface bundle's own filter), so a
//! blurred read's B-spline never shows a box filter's blocks.
//!
//! Three textures carry one: a layer's bake (`fn prepare`, once), and the two a blurred
//! read needs remade every frame, a layer's soft image (`sample_image_blur`,
//! [`SoftImage`]) and a memory whose effect calls `sample_feedback_blur`. All three are
//! `Rgba16Float`, so one pipeline serves them.

use crate::gpu::{GpuContext, COMPOSITE_FORMAT, PREPARED_FORMAT, PREPARE_MIPS_WGSL};
use crate::memory::color_pass;

/// Most levels a per-frame chain keeps: each is a render pass, and past 128 texels a
/// blur has stopped being a blur.
pub const FRAME_MIP_LEVELS: u32 = 8;

/// How many levels a per-frame chain over a `w` × `h` texture has.
pub fn frame_mip_levels(w: u32, h: u32) -> u32 {
    (32 - w.max(h).max(1).leading_zeros()).min(FRAME_MIP_LEVELS)
}

/// The halving pass.
pub struct MipPipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    /// Linear, clamped: the kernel is four bilinear taps.
    sampler: wgpu::Sampler,
}

impl MipPipeline {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mips layout"),
            entries: &[crate::gpu::texture_entry(0, wgpu::TextureViewDimension::D2, true), crate::gpu::sampler_entry(1)],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mips shader"),
            source: wgpu::ShaderSource::Wgsl(crate::gpu::compose_output_shader(PREPARE_MIPS_WGSL).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mips pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline =
            crate::gpu::fullscreen_pipeline(device, "mips pipeline", &pipeline_layout, &shader, "vs_main", "fs_main", PREPARED_FORMAT, None);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mips sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { pipeline, layout, sampler }
    }
}

/// One texture's levels, ready to remake: a view per level and the bind group that
/// reads each one into the next.
pub struct MipChain {
    levels: Vec<wgpu::TextureView>,
    /// `reads[l]` binds level `l`, drawn into level `l + 1`.
    reads: Vec<wgpu::BindGroup>,
}

impl MipChain {
    pub fn new(device: &wgpu::Device, mips: &MipPipeline, texture: &wgpu::Texture) -> Self {
        debug_assert_eq!(texture.format(), PREPARED_FORMAT);
        let levels: Vec<wgpu::TextureView> = (0..texture.mip_level_count())
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("mip level"),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let reads = levels[..levels.len() - 1]
            .iter()
            .map(|view| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mips bg"),
                    layout: &mips.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&mips.sampler) },
                    ],
                })
            })
            .collect();
        Self { levels, reads }
    }

    /// Level 0 alone: what a pass renders into (a view over every level can't be an
    /// attachment).
    pub fn base(&self) -> &wgpu::TextureView {
        &self.levels[0]
    }

    /// How many passes [`Self::encode`] makes.
    pub fn passes(&self) -> usize {
        self.reads.len()
    }

    /// Levels 1.. from level 0, one pass each. `writes(k)` places pass `k` of the
    /// chain in a timed span.
    pub fn encode<'w>(
        &self,
        mips: &MipPipeline,
        encoder: &mut wgpu::CommandEncoder,
        mut writes: impl FnMut(usize) -> Option<wgpu::RenderPassTimestampWrites<'w>>,
    ) {
        for (k, read) in self.reads.iter().enumerate() {
            let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
            let mut pass = color_pass(encoder, "mip", &self.levels[k + 1], clear, writes(k));
            pass.set_pipeline(&mips.pipeline);
            pass.set_bind_group(0, read, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// A layer's soft image: a canvas-sized copy of what `sample_image` returns, with a
/// mip chain, remade each frame the layer draws (`PassPlan::encode_soft`). Binding 14
/// of the layer's passes; `sample_image_blur` reads it.
pub struct SoftImage {
    texture: wgpu::Texture,
    /// Every level: what the passes bind.
    view: wgpu::TextureView,
    chain: MipChain,
}

impl SoftImage {
    pub fn new(gpu: &GpuContext, label: &str) -> Self {
        let (w, h) = (gpu.composite_width, gpu.composite_height);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("soft image [{label}]")),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: frame_mip_levels(w, h),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COMPOSITE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let chain = MipChain::new(&gpu.device, &gpu.mips, &texture);
        Self { texture, view, chain }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub fn chain(&self) -> &MipChain {
        &self.chain
    }

    pub fn size(&self) -> (u32, u32) {
        let s = self.texture.size();
        (s.width, s.height)
    }

    /// Its bytes, mips included (perf-monitor's GPU-MB inventory): 8 bytes a texel.
    pub fn gpu_bytes(&self) -> u64 {
        let (w, h) = self.size();
        8 * w as u64 * h as u64 * 4 / 3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_chain_stops_at_its_cap_and_at_one_texel() {
        assert_eq!(frame_mip_levels(1920, 1080), FRAME_MIP_LEVELS);
        assert_eq!(frame_mip_levels(1, 1), 1);
        assert_eq!(frame_mip_levels(40, 9), 6); // 40 → 20 → 10 → 5 → 2 → 1
    }
}
