//! The native operator preview's GPU side (§1b): the second swapchain (or the
//! bench's offscreen stand-in), its `fs_preview` / `fs_file` pipelines and bind
//! groups, the surface photos and the cached dark↔lit room photo, the blits,
//! `preview.snapshot`'s offscreen render, and the JPEG channel's `Downscaler`.

use super::*;

/// What a preview blit samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewInput {
    /// One leg's composite, no warp (the Show room's PREVIEW and WALL monitors).
    Leg(Leg),
    /// The projector's own final pass — live × design promote mix, the real
    /// warp LUT (indexed by uv), test pattern (Align).
    Program,
}

/// `fs_preview`'s group-1 uniform: `weights` = (dim, photo_weight,
/// light_weight, _); `surface` = (amount 0..1, the wall's linear luminance
/// where light lands, enabled, the room photo's gain) + `dials` — the physical wall
/// model (`wall_model.wgsl`), which replaces the two weights when enabled.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PreviewExtraUniforms {
    pub weights: [f32; 4],
    pub surface: [f32; 4],
    pub dials: crate::wall_model::WallDials,
}

impl PreviewExtraUniforms {
    pub fn new(dim: f32, photo_weight: f32, light_weight: f32) -> Self {
        Self {
            weights: [dim, photo_weight, light_weight, 0.0],
            surface: [0.0; 4],
            dials: Default::default(),
        }
    }

    /// Switch to the physical model at `amount` (0 = pure light), with the
    /// wall's luminance as its reflectance reference.
    pub fn with_surface(mut self, amount: Option<f32>, wall_luma: f32, room_gain: f32, dials: crate::wall_model::WallDials) -> Self {
        if let Some(a) = amount {
            self.surface = [a.clamp(0.0, 1.0), wall_luma.max(1e-3), 1.0, room_gain];
            self.dials = dials;
        }
        self
    }
}

/// The pack's bright crop (`surface_lit`) and the cached dark↔lit mix the
/// preview shows: the mix is baked into `target` only when the amount changes,
/// so at rest a mixed wall costs the same one texture read as a plain photo.
pub(super) struct PhotoBlend {
    pub(super) lit: wgpu::Texture,
    pub(super) lit_view: wgpu::TextureView,
    /// The lit crop's luminance under the regions: the reflectance reference.
    pub(super) lit_wall_luma: f32,
    pub(super) target: wgpu::Texture,
    pub(super) target_view: wgpu::TextureView,
    pub(super) uniform: wgpu::Buffer,
    pub(super) pipeline: wgpu::RenderPipeline,
    pub(super) bind_group: wgpu::BindGroup,
    /// The amount `target` holds; `None` until the first bake.
    pub(super) baked: Option<f32>,
}

/// `fs_file`'s uniform (Studio file preview, P1): where the image lands in
/// dest uv (contain-fit) and how to read it — mirrors `FileUniforms` in
/// `file_preview.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FilePreviewUniforms {
    pub image_box: [f32; 4],
    /// (bound, encoding, 1 / box width, 1 / box height).
    pub image_meta: [f32; 4],
}

impl FilePreviewUniforms {
    /// Nothing open: the slot shows black.
    pub fn empty() -> Self {
        Self { image_box: [0.0; 4], image_meta: [0.0; 4] }
    }

    /// An `image` (w×h px) contain-fitted into a `target` (w×h px) drawable.
    pub fn contain(image: (u32, u32), target: (u32, u32), encoding: ImageEncoding) -> Self {
        let ia = image.0.max(1) as f32 / image.1.max(1) as f32;
        let ta = target.0.max(1) as f32 / target.1.max(1) as f32;
        let (bw, bh) = if ia > ta { (1.0, ta / ia) } else { (ia / ta, 1.0) };
        let (x0, y0) = ((1.0 - bw) * 0.5, (1.0 - bh) * 0.5);
        Self {
            image_box: [x0, y0, x0 + bw, y0 + bh],
            image_meta: [1.0, encoding.as_f32(), 1.0 / bw.max(1e-6), 1.0 / bh.max(1e-6)],
        }
    }
}

/// What a preview present draws: a leg / the program view through
/// `fs_preview`, or (Studio P1) the file preview's bind group through
/// `fs_file` (`None` = nothing open → black).
#[derive(Clone, Copy)]
pub enum PreviewDraw<'a> {
    View(PreviewInput),
    File(Option<&'a wgpu::BindGroup>),
}

/// Where the preview blit lands: the underlay's swapchain, or (§2.10 bench)
/// an offscreen texture so a windowless run pays the same blit + decode.
pub(super) enum PreviewOut {
    Surface(wgpu::Surface<'static>),
    Offscreen {
        texture: wgpu::Texture,
        view: Arc<wgpu::TextureView>,
    },
}

/// One acquired preview image (see [`PreviewOut`]).
pub(super) enum PreviewFrame {
    Surface {
        frame: wgpu::SurfaceTexture,
        view: wgpu::TextureView,
    },
    Offscreen(Arc<wgpu::TextureView>),
}

impl PreviewFrame {
    fn view(&self) -> &wgpu::TextureView {
        match self {
            PreviewFrame::Surface { view, .. } => view,
            PreviewFrame::Offscreen(v) => v,
        }
    }

    fn present(self, queue: &wgpu::Queue) {
        if let PreviewFrame::Surface { frame, .. } = self {
            queue.present(frame);
        }
    }
}

/// Native operator-preview swapchain: a second surface the same device
/// blits onto — the Resolume-style preview. Runs `fs_preview`, the
/// final-pass math plus a preview-only group 1 (surface photo + weights).
///
/// Bind groups: one per leg (dummy 1×1 LUT, warp off — the §5.6 source
/// toggle: each leg renders with its own masters) and one
/// for the program view (the real LUT, which `fs_preview` indexes by uv
/// because this target is never the LUT's size — D4).
pub struct PreviewTarget {
    pub(super) out: PreviewOut,
    pub(super) config: wgpu::SurfaceConfiguration,
    pub(super) pipeline: wgpu::RenderPipeline,
    /// Studio file preview (P1): `fs_file` + its group 0 layout + uniform.
    pub(super) file_pipeline: wgpu::RenderPipeline,
    pub(super) file_layout: wgpu::BindGroupLayout,
    pub(super) file_buffer: wgpu::Buffer,
    pub(super) bind_group_live: wgpu::BindGroup,
    pub(super) bind_group_design: wgpu::BindGroup,
    /// Rebuilt whenever the warp LUT is reallocated (`resize_warp`).
    pub(super) bind_group_program: wgpu::BindGroup,
    /// `FinalPassUniforms`, rewritten per present from the caller's view.
    pub(super) buffer: wgpu::Buffer,
    pub(super) extra_layout: wgpu::BindGroupLayout,
    pub(super) extra_buffer: wgpu::Buffer,
    /// Dark photo + reflectance + weights; rebuilt when a photo changes.
    pub(super) extra_bind_group: wgpu::BindGroup,
    /// The same with the baked dark↔lit mix; drawn when `show_blend`.
    pub(super) extra_bind_group_blend: Option<wgpu::BindGroup>,
    /// The lit amount is > 0 (at 0 the dark photo draws directly).
    pub(super) show_blend: bool,
}

/// GPU thumbnail for the JPEG `preview` channel (D5): samples a composite
/// into a small `Rgba8UnormSrgb` target with a 3×3 bilinear-tap box filter
/// (`downscale.wgsl`), so the readback is ~230 KB of display-ready sRGB
/// bytes instead of the full linear f16 composite.
pub struct Downscaler {
    pub(super) pipeline: wgpu::RenderPipeline,
    pub(super) layout: wgpu::BindGroupLayout,
    pub(super) sampler: wgpu::Sampler,
    /// Reused while the size holds.
    pub(super) target: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    /// Bind group over the last source composite, reused while the source
    /// texture is the same object (a resize or leg change re-keys it).
    pub(super) source_group: Option<(wgpu::Texture, wgpu::BindGroup)>,
}

pub const THUMB_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

impl Downscaler {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("downscale bind group layout"),
            entries: &[texture_entry(0, wgpu::TextureViewDimension::D2, true), sampler_entry(1)],
        });
        let pipeline = output_pipeline(
            device,
            "downscale",
            compose_output_shader(DOWNSCALE_WGSL),
            &[Some(&layout)],
            "fs_main",
            THUMB_FORMAT,
        );
        let sampler = linear_clamp_sampler(device, "downscale sampler");
        Self {
            pipeline,
            layout,
            sampler,
            target: None,
            source_group: None,
        }
    }

    /// Encode `src` → a `width × height` thumbnail. Returns the target
    /// texture (to copy out of).
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> &wgpu::Texture {
        if !matches!(self.target, Some((_, _, w, h)) if w == width && h == height) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("preview thumbnail"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: THUMB_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.target = Some((texture, view, width, height));
        }
        if !matches!(&self.source_group, Some((held, _)) if held == src) {
            let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("downscale bind group"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.source_group = Some((src.clone(), group));
        }
        let (texture, view, _, _) = self.target.as_ref().expect("target just ensured");
        let (_, group) = self.source_group.as_ref().expect("source group just ensured");
        {
            let mut pass = clear_pass(encoder, "downscale pass", view, wgpu::Color::BLACK, None);
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        texture
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.target
            .as_ref()
            .map_or(0, |(t, ..)| crate::perf::texture_bytes(t))
    }
}

/// The native preview's pipeline: the final-pass shader's `fs_preview`
/// entry with group 0 = the final-pass layout (shared bind groups) and a
/// preview-only group 1 (surface photo + `PreviewExtraUniforms`).
pub(super) fn create_preview_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    final_bgl: &wgpu::BindGroupLayout,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    use wgpu::TextureViewDimension::D2;
    let extra_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("preview extra bind group layout"),
        entries: &[texture_entry(0, D2, true), uniform_entry(1), texture_entry(2, D2, true)],
    });
    let pipeline = output_pipeline(
        device,
        "preview",
        final_pass_shader(),
        &[Some(final_bgl), Some(&extra_bgl)],
        "fs_preview",
        format,
    );
    (extra_bgl, pipeline)
}

/// Studio file preview (P1): `fs_file` over one source texture + its
/// contain-fit uniform. Group 0 = (texture, sampler, uniform).
pub(super) fn create_file_preview_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("file preview bind group layout"),
        entries: &[texture_entry(0, wgpu::TextureViewDimension::D2, true), sampler_entry(1), uniform_entry(2)],
    });
    let pipeline = output_pipeline(
        device,
        "file preview",
        compose_output_shader(FILE_PREVIEW_WGSL),
        &[Some(&layout)],
        "fs_file",
        format,
    );
    (layout, pipeline)
}

pub(super) fn create_preview_extra_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    photo_view: &wgpu::TextureView,
    reflectance_view: &wgpu::TextureView,
    extra: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("preview extra bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(photo_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: extra.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(reflectance_view),
            },
        ],
    })
}

/// The dark↔lit bake: its pipeline, uniform and target, sized to hold the
/// larger photo per axis. `lit` is kept for `owned_bytes`.
pub(super) fn create_photo_blend(
    device: &wgpu::Device,
    dark_view: &wgpu::TextureView,
    dark_size: wgpu::Extent3d,
    lit: wgpu::Texture,
    lit_view: wgpu::TextureView,
    lit_wall_luma: f32,
    sampler: &wgpu::Sampler,
) -> PhotoBlend {
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    let lit_size = lit.size();
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("surface photo dark-lit mix"),
        size: wgpu::Extent3d {
            width: dark_size.width.max(lit_size.width),
            height: dark_size.height.max(lit_size.height),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("photo blend uniform"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    use wgpu::TextureViewDimension::D2;
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("photo blend bind group layout"),
        entries: &[texture_entry(0, D2, true), texture_entry(1, D2, true), sampler_entry(2), uniform_entry(3)],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("photo blend bind group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(dark_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lit_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: uniform.as_entire_binding() },
        ],
    });
    let pipeline = output_pipeline(
        device,
        "photo blend",
        compose_output_shader(PHOTO_BLEND_WGSL),
        &[Some(&layout)],
        "fs_photo_blend",
        FORMAT,
    );
    PhotoBlend { lit, lit_view, lit_wall_luma, target, target_view, uniform, pipeline, bind_group, baked: None }
}

pub(super) fn encode_photo_blend_bake(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    blend: &mut PhotoBlend,
    amount: f32,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    queue.write_buffer(&blend.uniform, 0, bytemuck::bytes_of(&[amount, 0.0, 0.0, 0.0]));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("photo blend bake"),
    });
    {
        let mut pass = clear_pass(&mut encoder, "photo blend bake pass", &blend.target_view, wgpu::Color::BLACK, timestamp_writes);
        pass.set_pipeline(&blend.pipeline);
        pass.set_bind_group(0, &blend.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    queue.submit(std::iter::once(encoder.finish()));
    blend.baked = Some(amount);
}

/// The photo's mean linear luminance under `coverage` (`LoadedPack::coverage`),
/// or over the whole frame when the masks cover nothing.
pub(crate) fn wall_luma(rgba: &[u8], width: u32, height: u32, coverage: &[u8]) -> f32 {
    let n = crate::pack::COVERAGE_GRID;
    let (w, h) = (width as usize, height as usize);
    let (mut sum, mut weight) = (0.0f64, 0.0f64);
    for (i, &c) in coverage.iter().enumerate() {
        let (x, y) = ((i % n) * w / n, (i / n) * h / n);
        let p = &rgba[(y * w + x) * 4..(y * w + x) * 4 + 3];
        sum += c as f64 * linear_luma(p) as f64;
        weight += c as f64;
    }
    if weight > 0.0 { (sum / weight) as f32 } else { mean_linear_luma(rgba) }
}

pub(super) fn linear_luma(p: &[u8]) -> f32 {
    let lin = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * lin(p[0]) + 0.7152 * lin(p[1]) + 0.0722 * lin(p[2])
}

/// Mean linear-light luminance of tightly packed sRGB RGBA8 pixels, sampled
/// on a sparse grid (a photo is megapixels; the mean needs a few thousand).
pub(super) fn mean_linear_luma(rgba: &[u8]) -> f32 {
    let px = rgba.len() / 4;
    let step = (px / 4096).max(1);
    let (mut sum, mut n) = (0.0f64, 0u32);
    for i in (0..px).step_by(step) {
        sum += linear_luma(&rgba[i * 4..i * 4 + 3]) as f64;
        n += 1;
    }
    if n == 0 { crate::wall_model::DEFAULT_WALL_LUMA } else { (sum / n as f64) as f32 }
}
impl GpuContext {
    /// Upload the pack's surface photo (tightly packed RGBA8, sRGB-encoded)
    /// for the preview's photo weight. Sampled as `Rgba8UnormSrgb`, so the
    /// shader sees linear light. Drops the dark↔lit mix, which reads this
    /// photo: upload the lit one after it.
    ///
    /// `coverage` is `LoadedPack::coverage`: the brightness that matters is the
    /// wall's where light can land, not a daylit sky's.
    pub fn set_surface_photo(&mut self, rgba: &[u8], width: u32, height: u32, coverage: &[u8]) {
        let (texture, view) = create_photo_texture(&self.device, &self.queue, width, height, rgba);
        self.photo_texture = texture;
        self.photo_view = view;
        self.photo_wall_luma = wall_luma(rgba, width, height, coverage);
        self.photo_blend = None;
        self.rebuild_preview_extra_groups();
    }

    /// Upload the pack's bright crop. Both photos stay on the GPU so moving
    /// the preview's dark↔lit slider costs no decode on the render thread.
    ///
    /// `reflectance` is the same photo with the show's region gains baked in: the
    /// wall's luminance is measured on `rgba`, since a gain corrects a material,
    /// not the exposure.
    pub fn set_surface_photo_lit(&mut self, rgba: &[u8], reflectance: &[u8], width: u32, height: u32, coverage: &[u8]) {
        let (lit, lit_view) = create_photo_texture(&self.device, &self.queue, width, height, reflectance);
        self.photo_blend = Some(create_photo_blend(
            &self.device,
            &self.photo_view,
            self.photo_texture.size(),
            lit,
            lit_view,
            wall_luma(rgba, width, height, coverage),
            &self.composite_sampler,
        ));
        self.rebuild_preview_extra_groups();
    }

    /// Point the preview's group 1 at the current photos: the room photo is the
    /// dark one or the baked mix, the reflectance always the lit crop if any.
    pub(super) fn rebuild_preview_extra_groups(&mut self) {
        let Some(pv) = self.preview.as_mut() else { return };
        let reflectance = self.photo_blend.as_ref().map_or(&self.photo_view, |b| &b.lit_view);
        pv.extra_bind_group = create_preview_extra_bind_group(
            &self.device,
            &pv.extra_layout,
            &self.photo_view,
            reflectance,
            &pv.extra_buffer,
        );
        pv.extra_bind_group_blend = self.photo_blend.as_ref().map(|b| {
            create_preview_extra_bind_group(&self.device, &pv.extra_layout, &b.target_view, reflectance, &pv.extra_buffer)
        });
    }

    /// How far the preview's wall photo is from dark (0) to lit (1). Takes
    /// effect at the next preview present; a pack without a lit photo stays dark.
    pub fn set_preview_lit(&mut self, amount: f32) {
        self.photo_lit_amount = amount.clamp(0.0, 1.0);
        if let Some(pv) = self.preview.as_mut() {
            pv.show_blend = self.photo_lit_amount > 0.0;
        }
    }

    /// The shown wall's lit amount: 0 without a lit photo.
    pub(super) fn shown_lit_amount(&self) -> f32 {
        self.photo_blend.as_ref().map_or(0.0, |_| self.photo_lit_amount)
    }

    /// The cached mix must be rebaked before the next preview draw. Amount 0
    /// draws the dark photo directly, so it never needs one.
    pub fn photo_blend_needs_bake(&self) -> bool {
        let amount = self.shown_lit_amount();
        amount > 0.0 && self.photo_blend.as_ref().is_some_and(|b| b.baked != Some(amount))
    }

    /// Refill the cached mix (its own submit, like the preview). Edit-triggered,
    /// never per frame: guard with `photo_blend_needs_bake`.
    pub fn bake_photo_blend(&mut self, timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>) {
        let amount = self.shown_lit_amount();
        if let Some(blend) = self.photo_blend.as_mut() {
            encode_photo_blend_bake(&self.device, &self.queue, blend, amount, timestamp_writes);
        }
    }

    /// The reflectance photo's luminance under the regions, so a typical lit
    /// patch of wall reflects the light 1:1.
    pub fn wall_luma(&self) -> f32 {
        self.photo_blend.as_ref().map_or(self.photo_wall_luma, |b| b.lit_wall_luma)
    }

    /// The gain on the shown room photo: the calibrated room level at dark ↔ lit 0,
    /// where the darkened surface should read as a dim room. It eases to 1 at the lit
    /// crop, geometrically like the bake.
    pub fn room_gain(&self) -> f32 {
        self.wall_room_level.powf(1.0 - self.shown_lit_amount())
    }

    /// Attach the native preview surface (app-collapse Step 3). Idempotent
    /// per target: a second call replaces the previous preview wholesale.
    pub fn attach_preview(
        &mut self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let surface = self
            .instance
            .create_surface(target)
            .context("creating preview surface")?;
        let mut config = window_config(&surface, &self.adapter, width, height, PREVIEW_FRAME_LATENCY);
        config.present_mode = preview_present_mode(&surface.get_capabilities(&self.adapter).present_modes);
        surface.configure(&self.device, &config);
        let (format, mode) = (config.format, config.present_mode);
        self.install_preview(PreviewOut::Surface(surface), config);
        log::info!("preview surface attached ({width}x{height}, {format:?}, {mode:?})");
        Ok(())
    }

    /// §2.10 bench: a preview target with no surface — the blit lands in an
    /// offscreen `Rgba8UnormSrgb` texture, so a windowless run pays the
    /// same preview work (e.g. the Studio file preview's decode + blit).
    pub fn attach_preview_offscreen(&mut self, width: u32, height: u32) {
        let config = output_config(wgpu::TextureFormat::Rgba8UnormSrgb, width, height, wgpu::CompositeAlphaMode::Opaque);
        let (texture, view) = create_offscreen_output(&self.device, &config);
        self.install_preview(
            PreviewOut::Offscreen { texture, view: Arc::new(view) },
            config,
        );
        log::info!("offscreen preview target attached ({width}x{height})");
    }

    pub(super) fn install_preview(&mut self, out: PreviewOut, config: wgpu::SurfaceConfiguration) {
        let format = config.format;
        // Same shader as the projector pass, `fs_preview` entry, compiled
        // for the preview surface's own format; uniforms written per present.
        let (extra_layout, pipeline) =
            create_preview_pipeline(&self.device, format, &self.final_bind_group_layout);
        let (file_layout, file_pipeline) = create_file_preview_pipeline(&self.device, format);
        let buffer = uniform_buffer(&self.device, "preview blit uniform", bytemuck::bytes_of(&FinalPassUniforms::identity()));
        let file_buffer = uniform_buffer(&self.device, "file preview uniform", bytemuck::bytes_of(&FilePreviewUniforms::empty()));
        let (bind_group_live, bind_group_design) = self.leg_bind_groups(&buffer);
        let bind_group_program = self.program_bind_group(&buffer);
        let extra_buffer =
            uniform_buffer(&self.device, "preview extra uniform", bytemuck::bytes_of(&PreviewExtraUniforms::new(1.0, 0.0, 1.0)));
        let reflectance = self.photo_blend.as_ref().map_or(&self.photo_view, |b| &b.lit_view);
        let extra_bind_group =
            create_preview_extra_bind_group(&self.device, &extra_layout, &self.photo_view, reflectance, &extra_buffer);
        let extra_bind_group_blend = self
            .photo_blend
            .as_ref()
            .map(|b| create_preview_extra_bind_group(&self.device, &extra_layout, &b.target_view, reflectance, &extra_buffer));
        self.preview = Some(PreviewTarget {
            out,
            config,
            pipeline,
            file_pipeline,
            file_layout,
            file_buffer,
            bind_group_live,
            bind_group_design,
            bind_group_program,
            buffer,
            extra_layout,
            extra_buffer,
            extra_bind_group,
            extra_bind_group_blend,
            show_blend: self.photo_lit_amount > 0.0,
        });
    }

    pub fn resize_preview(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let Some(pv) = self.preview.as_mut() {
            if pv.config.width == width && pv.config.height == height {
                return;
            }
            pv.config.width = width;
            pv.config.height = height;
            match &mut pv.out {
                PreviewOut::Surface(surface) => surface.configure(&self.device, &pv.config),
                PreviewOut::Offscreen { texture, view } => {
                    let (t, v) = create_offscreen_output(&self.device, &pv.config);
                    *texture = t;
                    *view = Arc::new(v);
                }
            }
        }
    }

    /// The preview's next image. `None` = skip this frame (a swapchain that
    /// was `Lost`/`Outdated` got reconfigured, or its window just got covered).
    pub(super) fn acquire_preview(pv: &PreviewTarget, device: &wgpu::Device) -> Result<Option<PreviewFrame>, AcquireError> {
        match &pv.out {
            PreviewOut::Surface(surface) => match acquired(surface.get_current_texture()) {
                Ok(frame) => {
                    let view = frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    Ok(Some(PreviewFrame::Surface { frame, view }))
                }
                Err(AcquireError::Lost | AcquireError::Outdated) => {
                    surface.configure(device, &pv.config);
                    Ok(None)
                }
                Err(AcquireError::Occluded) => Ok(None),
                Err(e) => Err(e),
            },
            PreviewOut::Offscreen { view, .. } => Ok(Some(PreviewFrame::Offscreen(Arc::clone(view)))),
        }
    }

    /// Does the preview land on a real swapchain (the app's underlay), not
    /// the bench's offscreen texture? Only those presents count in
    /// `perf.preview`.
    pub fn preview_is_surface(&self) -> bool {
        self.preview.as_ref().is_some_and(|pv| matches!(pv.out, PreviewOut::Surface(_)))
    }

    /// Blit onto the preview surface and present. Self-heals
    /// `Lost`/`Outdated` by reconfiguring (frame skipped); other errors are
    /// returned. No-op without an attached preview. Returns whether a frame
    /// was submitted.
    ///
    /// The caller builds `uniforms` for `input`: a leg's own masters with
    /// the warp off for `Leg` (the per-leg groups bind a dummy LUT, so a
    /// warp flag there is cleared), the projector's exact uniforms for
    /// `Program`.
    ///
    /// §3.1 caveat: the *caller* must ensure the preview view is visible —
    /// `get_current_texture` on an occluded macOS window blocks the render
    /// thread just like the projector swapchain does.
    ///
    /// `write_uniforms = false` skips re-uploading `uniforms` / `extra`
    /// when the caller knows the buffers already hold them (each
    /// `write_buffer` is a staging allocation in wgpu-core).
    pub fn render_preview(
        &self,
        input: PreviewInput,
        uniforms: FinalPassUniforms,
        extra: PreviewExtraUniforms,
        write_uniforms: bool,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> Result<bool, AcquireError> {
        let Some(pv) = self.preview.as_ref() else {
            return Ok(false);
        };
        if write_uniforms {
            self.write_preview_uniforms(input, uniforms, extra);
        }
        let Some(frame) = Self::acquire_preview(pv, &self.device)? else {
            return Ok(false);
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview blit encoder"),
            });
        Self::encode_preview_pass(pv, &mut encoder, frame.view(), PreviewDraw::View(input), timestamp_writes);
        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present(&self.queue);
        Ok(true)
    }

    /// Upload what a preview pass reads next; a leg view never gets the warp (it binds a dummy LUT).
    pub fn write_preview_uniforms(&self, input: PreviewInput, mut uniforms: FinalPassUniforms, extra: PreviewExtraUniforms) {
        let Some(pv) = self.preview.as_ref() else { return };
        if input != PreviewInput::Program {
            uniforms.adjust[3] = 0.0;
        }
        self.queue.write_buffer(&pv.buffer, 0, bytemuck::bytes_of(&uniforms));
        self.queue.write_buffer(&pv.extra_buffer, 0, bytemuck::bytes_of(&extra));
    }

    /// Studio file preview (P1): upload `source`'s frame at `playhead_sec`
    /// (a no-op for stills) and blit it contain-fit — never a leg. `file`
    /// `None` clears the slot to black. `uniforms` is written only when
    /// `Some` (the caller tracks changes). Returns whether a frame was
    /// submitted, so the caller knows to recycle the source's staging slots.
    pub fn render_preview_file(
        &self,
        file: Option<(&mut crate::video::ImageSource, &wgpu::BindGroup)>,
        playhead_sec: f64,
        uniforms: Option<FilePreviewUniforms>,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> Result<bool, AcquireError> {
        let Some(pv) = self.preview.as_ref() else {
            return Ok(false);
        };
        if let Some(u) = uniforms {
            self.queue.write_buffer(&pv.file_buffer, 0, bytemuck::bytes_of(&u));
        }
        let Some(frame) = Self::acquire_preview(pv, &self.device)? else {
            return Ok(false);
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("file preview encoder"),
            });
        let group = match file {
            Some((source, group)) => {
                source.encode_upload(&mut encoder, playhead_sec, crate::video::ClipWindow::FULL);
                Some(group)
            }
            None => None,
        };
        Self::encode_preview_pass(pv, &mut encoder, frame.view(), PreviewDraw::File(group), timestamp_writes);
        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present(&self.queue);
        Ok(true)
    }

    /// Bind group for the Studio file preview over one opened source's
    /// texture. `None` without an attached preview.
    pub fn file_preview_bind_group(&self, view: &wgpu::TextureView) -> Option<wgpu::BindGroup> {
        let pv = self.preview.as_ref()?;
        Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("file preview bind group"),
            layout: &pv.file_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.image_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pv.file_buffer.as_entire_binding(),
                },
            ],
        }))
    }

    /// The preview blit itself, onto any view in the preview surface's
    /// format — the swapchain frame, or `preview.snapshot`'s offscreen
    /// target. Uniforms must already be written (`render_preview` /
    /// `render_preview_file`). `File(None)` just clears to black.
    pub(super) fn encode_preview_pass(
        pv: &PreviewTarget,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        draw: PreviewDraw<'_>,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = clear_pass(encoder, "preview blit pass", view, wgpu::Color::BLACK, timestamp_writes);
        match draw {
            PreviewDraw::View(input) => {
                pass.set_pipeline(&pv.pipeline);
                pass.set_bind_group(
                    0,
                    match input {
                        PreviewInput::Leg(Leg::Live) => &pv.bind_group_live,
                        PreviewInput::Leg(Leg::Design) => &pv.bind_group_design,
                        PreviewInput::Program => &pv.bind_group_program,
                    },
                    &[],
                );
                let extra = pv.extra_bind_group_blend.as_ref().filter(|_| pv.show_blend);
                pass.set_bind_group(1, extra.unwrap_or(&pv.extra_bind_group), &[]);
                pass.draw(0..3, 0..1);
            }
            PreviewDraw::File(Some(group)) => {
                pass.set_pipeline(&pv.file_pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.draw(0..3, 0..1);
            }
            PreviewDraw::File(None) => {}
        }
    }

    /// `preview.snapshot`: render exactly what the native preview shows
    /// (same draw, uniforms and weights as the last present) into an
    /// offscreen `width × height` texture in the preview surface's format,
    /// and copy it into a fresh readback buffer. Returns the buffer, its
    /// padded row pitch, and whether the bytes are BGRA. `None` without an
    /// attached preview.
    pub fn encode_preview_snapshot(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        draw: PreviewDraw<'_>,
        width: u32,
        height: u32,
    ) -> Option<(wgpu::Buffer, u32, bool)> {
        let pv = self.preview.as_ref()?;
        let format = pv.config.format;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview snapshot target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self::encode_preview_pass(pv, encoder, &view, draw, None);
        let (buffer, bytes_per_row) = self.encode_readback(encoder, &texture, width, height);
        let bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        Some((buffer, bytes_per_row, bgra))
    }

    /// Physical size of the attached preview surface (the slot's drawable).
    pub fn preview_size(&self) -> Option<(u32, u32)> {
        self.preview.as_ref().map(|p| (p.config.width, p.config.height))
    }

    /// The preview's two leg views (live, design) over its own uniform buffer.
    fn leg_bind_groups(&self, buffer: &wgpu::Buffer) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let make_group = |label: &str, view: &wgpu::TextureView, mix_view: &wgpu::TextureView| {
            create_final_bind_group(
                &self.device,
                &self.final_bind_group_layout,
                label,
                view,
                &self.composite_sampler,
                buffer,
                mix_view,
                // §5.14 — never the real LUT here (see `warp_dummy_view`).
                &self.warp_dummy_view,
                &self.overlay_view,
                &self.correction_view,
            )
        };
        let design_view = self.design_view.as_ref().unwrap_or(&self.composite_view);
        // LIVE binds the design composite as its mix partner: during a TAKE
        // the caller passes the promote mix, so the PROGRAM monitor shows the
        // crossfade the wall gets (mix 0 otherwise — live only). DESIGN's
        // mix is always 0; it binds itself again to satisfy the layout.
        (
            make_group("preview blit bind group (live)", &self.composite_view, design_view),
            make_group("preview blit bind group (design)", design_view, design_view),
        )
    }

    /// Re-point the leg views at a new correction photo.
    pub(super) fn rebuild_preview_leg_groups(&mut self) {
        let Some(pv) = self.preview.as_ref() else { return };
        let (live, design) = self.leg_bind_groups(&pv.buffer);
        let pv = self.preview.as_mut().expect("checked");
        pv.bind_group_live = live;
        pv.bind_group_design = design;
    }

    /// The preview's program view: the projector's exact inputs (real LUT,
    /// overlay) over the preview's own uniform buffer.
    pub(super) fn program_bind_group(&self, buffer: &wgpu::Buffer) -> wgpu::BindGroup {
        create_final_bind_group(
            &self.device,
            &self.final_bind_group_layout,
            "preview bind group (program)",
            &self.composite_view,
            &self.composite_sampler,
            buffer,
            self.design_view.as_ref().unwrap_or(&self.composite_view),
            &self.warp.view,
            &self.overlay_view,
            &self.correction_view,
        )
    }
}
