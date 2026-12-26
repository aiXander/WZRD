//! Image inputs for effects (gig plan C5, roadmap §5.9): the texture behind
//! a layer's `image` param, sampled in WGSL via `sample_image(uv)`.
//!
//! Two sources: a **still** (PNG/JPEG, uploaded once) and a **clip** (a HAP or
//! DXV3 DXT1 `.mov`, decoded on its own thread). A source is opened once per (plan,
//! layer) at plan build and owned by the plan, so it travels with the
//! plan through the §2.6 promote pointer swap — a clip never reopens or
//! jumps at TAKE — and a rebuild of the same leg hands it on to the new
//! plan (`compositor::Carry::Replace`), so a scene edit never reopens it
//! either. A clip opens with the frame at its playhead already in the
//! texture, so even a fresh one never shows black or frame 0 first.
//! Opening never fails the plan: a missing, unreadable or unsupported file
//! becomes a per-layer warning and that layer samples transparent
//! black.
//!
//! **The staging-ring invariant (§5.9).** Each clip stream owns a ring of
//! [`RING_SLOTS`] `MAP_WRITE` staging buffers. Its decode thread does all
//! disk I/O, unpacking and row padding, writing straight into a mapped slot,
//! then unmaps it and reports `ready{slot, frame}` over a channel. The
//! render thread's only contact with video is one `copy_buffer_to_texture`
//! per stream per new frame, plus re-mapping consumed slots after submit
//! (the map callback hands them back to the decoder). Decode falling behind
//! never stalls a frame: within the `near_playhead` tolerance the previous
//! frame stays up (a stutter); further behind, the clip unbinds and its layer
//! reads transparent until its frame lands.
//!
//! **Playhead (C5):** `(leg transport seconds × rate + offset) rem_euclid
//! duration` — the offset (owned by the plan) only moves when a rate edit
//! needs the position held continuous. HAP and DXV are all-intra, so any
//! frame is a free seek. A [`ClipWindow`] (trim + bounce) maps that playhead into part
//! of the clip; frame arithmetic then wraps inside the window, so its seam
//! prefetches and presents like the end of a whole clip.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use wgpu::util::DeviceExt;

use crate::dxv;
use crate::gpu::{GpuContext, ImageEncoding};
use crate::perf::{ClipStats, ThreadCpu};

/// Staging slots per clip stream: up to three prefetched frames plus one in
/// transit back to the decoder.
pub const RING_SLOTS: usize = 4;

/// The slot that carries the frame a clip opens on (see `open_clip`).
const FIRST_SLOT: usize = 0;

/// The part of a clip a layer plays (fractions of its duration) and how it
/// repeats. Pure: the raw playhead stays on the plan, this only maps it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipWindow {
    pub start: f64,
    pub end: f64,
    /// Back and forth instead of wrapping.
    pub bounce: bool,
    /// A seamless loop: seconds of clip over which the window's end cross-fades
    /// into its start (capped at half the window), so the loop has no jump.
    /// 0 = a plain loop. The playhead runs `[in + seam, out)`; over its last
    /// `seam` seconds a second stream on the same file plays `[in, in + seam)`
    /// and `sample_image` blends it in ([`Self::seam_at`]), so the loop is
    /// `seam` shorter. Never with `bounce`, which has no seam to hide.
    pub seam: f64,
}

/// A seamless loop's fade is at most this share of its window: at half, the
/// whole loop is one long cross-fade.
const MAX_SEAM_SHARE: f64 = 0.5;

impl ClipWindow {
    pub const FULL: Self = Self { start: 0.0, end: 1.0, bounce: false, seam: 0.0 };

    /// The clip time a raw playhead shows. The whole clip passes it through
    /// (`ClipInfo::frame_at` wraps), which keeps the stateless C5 playhead
    /// exact for every clip without settings.
    pub fn map(&self, raw_sec: f64, duration_sec: f64) -> f64 {
        if *self == Self::FULL {
            return raw_sec;
        }
        let (a, b) = (self.start * duration_sec, self.end * duration_sec);
        let len = (b - a).max(1e-6);
        let t = if self.bounce {
            let p = raw_sec.rem_euclid(2.0 * len);
            if p < len { p } else { 2.0 * len - p }
        } else if let Some((_, _, fade)) = self.seam_span(duration_sec) {
            fade + raw_sec.rem_euclid(len - fade)
        } else {
            raw_sec.rem_euclid(len)
        };
        // Stay inside: the out point of a whole clip would wrap to frame 0.
        (a + t).min(b - 1e-6).max(a)
    }

    /// The raw playhead that shows clip time `t` (seconds, clamped into the
    /// window): the inverse of [`Self::map`], a bounce's forward half. A time
    /// inside a seamless loop's head is shown by the fade, near its end.
    pub fn raw_at(&self, t: f64, duration_sec: f64) -> f64 {
        if *self == Self::FULL {
            return t.clamp(0.0, duration_sec);
        }
        let (a, b) = (self.start * duration_sec, self.end * duration_sec);
        let t = t.clamp(a, b);
        match self.seam_span(duration_sec) {
            Some((_, len, fade)) if t < a + fade => t - a + len - 2.0 * fade,
            Some((_, _, fade)) => t - a - fade,
            None => t - a,
        }
    }

    /// Where a playhead picks up when this window replaces `from` (a trim, the
    /// loop mode or a seamless fade changed): the raw playhead that keeps showing
    /// the clip time `from` showed at `raw_sec`, so a dial move never jumps the
    /// picture. A time inside a seamless loop's head, which only its fade shows,
    /// plays on from the body's first frame, the nearest one the playhead shows.
    pub fn raw_continuing(&self, from: &ClipWindow, raw_sec: f64, duration_sec: f64) -> f64 {
        if duration_sec <= 0.0 {
            return raw_sec;
        }
        // A whole-clip window passes the raw playhead through unwrapped.
        let t = from.map(raw_sec, duration_sec).rem_euclid(duration_sec);
        match self.seam_span(duration_sec) {
            Some((a, _, fade)) => self.raw_at(t.max(a + fade), duration_sec),
            None => self.raw_at(t, duration_sec),
        }
    }

    /// A seamless loop's `(in point, window length, fade)` in seconds; `None`
    /// for any other window.
    fn seam_span(&self, duration_sec: f64) -> Option<(f64, f64, f64)> {
        if self.seam <= 0.0 || self.bounce {
            return None;
        }
        let len = ((self.end - self.start) * duration_sec).max(1e-6);
        Some((self.start * duration_sec, len, self.seam.min(len * MAX_SEAM_SHARE)))
    }

    /// Seconds of raw playhead one pass takes, in point to out point.
    pub fn pass_sec(&self, duration_sec: f64) -> f64 {
        match self.seam_span(duration_sec) {
            Some((_, len, fade)) => len - fade,
            None => ((self.end - self.start) * duration_sec).max(1e-6),
        }
    }

    /// A seamless loop's second picture at a raw playhead: the clip time its
    /// start plays at while the end fades into it, and the blend weight
    /// (eased, so both ends of the fade are exactly one picture). Between
    /// fades it waits on the frame the next fade starts from, with weight 0:
    /// the in point, or the end of the fade for a clip playing in `reverse`.
    /// `None` without a seam.
    pub fn seam_at(&self, raw_sec: f64, duration_sec: f64, reverse: bool) -> Option<(f64, f32)> {
        let (a, len, fade) = self.seam_span(duration_sec)?;
        let s = raw_sec.rem_euclid(len - fade) - (len - 2.0 * fade);
        if s <= 0.0 {
            return Some((if reverse { a + fade - 1e-6 } else { a }, 0.0));
        }
        let x = (s / fade).min(1.0) as f32;
        Some((a + s, x * x * (3.0 - 2.0 * x)))
    }

    /// `[lo, hi)`: the frames the playhead plays (a seamless loop's past its
    /// head), so the stream's prefetch wraps where the playhead does.
    fn frames(&self, info: &ClipInfo) -> (u32, u32) {
        let (lo, hi) = self.window_frames(info);
        match self.seam_span(info.duration_sec()) {
            Some((a, _, fade)) => (info.frame_at(a + fade).clamp(lo, hi - 1), hi),
            None => (lo, hi),
        }
    }

    /// `[lo, hi)`: the frames a seamless loop's second stream plays, its head
    /// and the frame where the body takes over (the fade can end inside it).
    /// Its prefetch wraps back to the in point, ready for the next fade.
    fn head_frames(&self, info: &ClipInfo) -> (u32, u32) {
        let (lo, hi) = self.window_frames(info);
        let body = self.frames(info).0;
        (lo, (body + 1).min(hi).max(lo + 1))
    }

    /// `[lo, hi)`: the frames of `info` the window covers.
    fn window_frames(&self, info: &ClipInfo) -> (u32, u32) {
        let n = info.samples.len() as u32;
        if self.start <= 0.0 && self.end >= 1.0 {
            return (0, n);
        }
        let d = info.duration_sec();
        let lo = info.frame_at(self.start * d);
        let hi = info.frame_at((self.end * d - 1e-6).max(self.start * d)) + 1;
        (lo.min(n.saturating_sub(1)), hi.clamp(lo + 1, n.max(lo + 1)))
    }
}

/// An opened image input.
pub struct ImageSource {
    kind: SourceKind,
    view: wgpu::TextureView,
    encoding: ImageEncoding,
    /// Pixel size — C5 places the image by its aspect ("contain").
    size: (u32, u32),
}

enum SourceKind {
    /// Held to keep the texture alive; the view is what bind groups use.
    Still { _texture: wgpu::Texture },
    /// A chain stage's output: the same texture is its target and the next
    /// stage's `image` (`PassPlan::encode_stages`).
    Stage { texture: wgpu::Texture },
    Clip {
        stream: Box<ClipStream>,
        /// A seamless loop's second stream on the same file ([`ClipWindow::seam`]),
        /// opened when a window first asks for one and kept until the clip
        /// leaves. Between fades it holds one frame and costs nothing.
        seam: Option<Box<SeamStream>>,
    },
}

struct SeamStream {
    stream: ClipStream,
    view: wgpu::TextureView,
}

impl ImageSource {
    /// A canvas-sized target for a chain stage. Linear light and premultiplied,
    /// exactly what an effect returns, and starts transparent.
    pub fn stage_output(gpu: &GpuContext) -> Self {
        let size = (gpu.composite_width, gpu.composite_height);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("chain stage output"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::gpu::COMPOSITE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self { kind: SourceKind::Stage { texture }, view, encoding: ImageEncoding::Premultiplied, size }
    }

    /// Open `path` by extension: `.mov` → clip stream, `.png`/`.jpg` →
    /// still. A clip starts with the frame at `playhead_sec` in its texture.
    pub fn open(gpu: &GpuContext, path: &Path, playhead_sec: f64, window: ClipWindow) -> Result<Self> {
        Self::open_with(OpenGpu::of(gpu), path, playhead_sec, window)
    }

    /// [`Self::open`] for many inputs at once, in parallel — one result per
    /// `(path, playhead_sec)` job, in job order. Each open is file I/O, a
    /// first-frame decode (or a whole still) and GPU creation: a few ms per
    /// clip, which a plan build that brings in many clips (a clip-set
    /// `scene.load`, the design rebuild after a TAKE) used to pay serially
    /// on the render thread. Workers are capped at the core count.
    pub fn open_many(gpu: &GpuContext, jobs: &[(PathBuf, f64, ClipWindow)]) -> Vec<Result<Self>> {
        Self::open_many_with(OpenGpu::of(gpu), jobs)
    }

    /// [`Self::open_many`] on a thread of its own, for a caller that can't afford
    /// even the join on the render thread (a whole piece's clips arriving during a
    /// show, `feeds.rs`). `None` when the thread won't start: open in line then.
    pub fn spawn_open_many(
        gpu: &GpuContext,
        jobs: Vec<(PathBuf, f64, ClipWindow)>,
    ) -> Option<crossbeam_channel::Receiver<Vec<Result<Self>>>> {
        let (tx, rx) = crossbeam_channel::bounded(1);
        let (device, queue, bc_supported) = (gpu.device.clone(), gpu.queue.clone(), gpu.bc_supported);
        std::thread::Builder::new()
            .name("image-open".into())
            .spawn(move || {
                let ctx = OpenGpu { device: &device, queue: &queue, bc_supported };
                let _ = tx.send(Self::open_many_with(ctx, &jobs));
            })
            .map_err(|e| log::warn!("image open thread failed to start: {e}"))
            .ok()?;
        Some(rx)
    }

    fn open_many_with(ctx: OpenGpu<'_>, jobs: &[(PathBuf, f64, ClipWindow)]) -> Vec<Result<Self>> {
        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(jobs.len());
        if workers <= 1 {
            return jobs.iter().map(|(p, t, w)| Self::open_with(ctx, p, *t, *w)).collect();
        }
        let next = AtomicUsize::new(0);
        let mut out: Vec<Option<Result<Self>>> = jobs.iter().map(|_| None).collect();
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    s.spawn(|| {
                        let mut done = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some((path, t, w)) = jobs.get(i) else { break };
                            done.push((i, Self::open_with(ctx, path, *t, *w)));
                        }
                        done
                    })
                })
                .collect();
            for h in handles {
                // A panicked worker's jobs stay `None` → an error below.
                if let Ok(done) = h.join() {
                    for (i, r) in done {
                        out[i] = Some(r);
                    }
                }
            }
        });
        out.into_iter()
            .map(|r| r.unwrap_or_else(|| Err(anyhow!("opening the image panicked"))))
            .collect()
    }

    fn open_with(gpu: OpenGpu<'_>, path: &Path, playhead_sec: f64, window: ClipWindow) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match ext.as_str() {
            "png" | "jpg" | "jpeg" => open_still(gpu, path),
            "mov" => open_clip(gpu, path, playhead_sec, window),
            other => bail!(
                "unsupported image input {:?} (extension {other:?}; expected a HAP or DXV .mov, \
                 or a .png / .jpg still)",
                path.display().to_string()
            ),
        }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub fn encoding(&self) -> ImageEncoding {
        self.encoding
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Whether the texture shows (close to) the frame at `playhead_sec`, so
    /// a pass may sample it. Stills always do. A clip whose stream sat idle
    /// (muted, picked out, an unrendered design leg) still holds the frame
    /// from when it stopped; showing that would flash old content before
    /// the decoder catches up, so it reads as not current until it is.
    /// `step_sec` is the playhead's advance per render frame: normal decode
    /// lag (a few frames behind at high rates) stays within tolerance and
    /// never blinks.
    pub fn is_current(&self, playhead_sec: f64, step_sec: f64, window: ClipWindow) -> bool {
        match &self.kind {
            SourceKind::Still { .. } | SourceKind::Stage { .. } => true,
            SourceKind::Clip { stream, .. } => stream.shows(playhead_sec, step_sec, window.frames(&stream.info)),
        }
    }

    /// The texture holds a frame of this source (any frame, not necessarily
    /// the playhead's): safe to sample without a colour cast.
    pub fn has_frame(&self) -> bool {
        match &self.kind {
            SourceKind::Still { .. } | SourceKind::Stage { .. } => true,
            SourceKind::Clip { stream, .. } => stream.current.is_some(),
        }
    }

    /// Render thread, before the composite pass that samples this source:
    /// ask for the frame at `playhead_sec` and encode the upload of the
    /// freshest ready one. No-op for stills.
    pub fn encode_upload(&mut self, encoder: &mut wgpu::CommandEncoder, playhead_sec: f64, window: ClipWindow) {
        if let SourceKind::Clip { stream, .. } = &mut self.kind {
            let frames = window.frames(&stream.info);
            stream.advance(Some(encoder), playhead_sec, frames);
        }
    }

    /// Render thread, on a frame whose leg doesn't render but will soon
    /// (a design leg paced to its preview): everything
    /// [`Self::encode_upload`] does but the copy — the want goes out at the
    /// per-frame playhead stride, ready frames that fell behind go back to
    /// the decoder, the best one stays queued for the next render. Pair it
    /// with [`Self::after_submit`]. No-op for stills.
    pub fn feed(&mut self, playhead_sec: f64, window: ClipWindow) {
        if let SourceKind::Clip { stream, .. } = &mut self.kind {
            let frames = window.frames(&stream.info);
            stream.advance(None, playhead_sec, frames);
        }
    }

    /// Open a seamless loop's second stream if `window` has a seam and this
    /// clip has none yet. Cheap (a file handle, a texture, a staging ring and
    /// an idle thread; nothing is decoded here), so a plan build may call it
    /// on the render thread. A failure only warns: the loop then jumps.
    pub fn ensure_seam(&mut self, gpu: &GpuContext, window: ClipWindow) {
        open_seam(&mut self.kind, OpenGpu::of(gpu), window);
    }

    /// The seam stream's texture, for binding 7 / 16 (`sample_image`'s seamless loop).
    pub fn seam_view(&self) -> Option<&wgpu::TextureView> {
        match &self.kind {
            SourceKind::Clip { seam: Some(s), .. } => Some(&s.view),
            _ => None,
        }
    }

    /// [`Self::encode_upload`] (with an encoder) or [`Self::feed`] (without) for
    /// the seam stream at `head_sec` ([`ClipWindow::seam_at`]). No-op without one.
    pub fn advance_seam(&mut self, encoder: Option<&mut wgpu::CommandEncoder>, head_sec: f64, window: ClipWindow) {
        if let SourceKind::Clip { stream, seam: Some(s) } = &mut self.kind {
            s.stream.advance(encoder, head_sec, window.head_frames(&stream.info));
        }
    }

    /// The seam stream's texture holds (close to) the frame at `head_sec`.
    pub fn seam_shows(&self, head_sec: f64, step_sec: f64, window: ClipWindow) -> bool {
        match &self.kind {
            SourceKind::Clip { stream, seam: Some(s) } => s.stream.shows(head_sec, step_sec, window.head_frames(&stream.info)),
            _ => false,
        }
    }

    /// Render thread, after the frame's submit: hand consumed staging slots
    /// back to the decoder.
    pub fn after_submit(&mut self) {
        if let SourceKind::Clip { stream, seam } = &mut self.kind {
            stream.recycle();
            if let Some(s) = seam {
                s.stream.recycle();
            }
        }
    }

    pub fn is_clip(&self) -> bool {
        matches!(self.kind, SourceKind::Clip { .. })
    }

    /// A clip's `(fps, frames, duration_sec)`; `None` for a still.
    pub fn clip_timing(&self) -> Option<(f64, u32, f64)> {
        match &self.kind {
            SourceKind::Still { .. } | SourceKind::Stage { .. } => None,
            SourceKind::Clip { stream: c, .. } => Some((
                c.info.fps(),
                c.info.samples.len() as u32,
                c.info.duration_sec(),
            )),
        }
    }

    /// Perf-monitor PM1 GPU-MB inventory: the texture, plus a clip's
    /// staging ring (and its seam stream's).
    pub fn gpu_bytes(&self) -> u64 {
        match &self.kind {
            SourceKind::Still { _texture } => crate::perf::texture_bytes(_texture),
            SourceKind::Stage { texture } => crate::perf::texture_bytes(texture),
            SourceKind::Clip { stream, seam } => {
                stream.gpu_bytes() + seam.as_ref().map_or(0, |s| s.stream.gpu_bytes())
            }
        }
    }
}

/// [`ImageSource::ensure_seam`], also run by `open_clip` on its worker thread.
fn open_seam(kind: &mut SourceKind, gpu: OpenGpu<'_>, window: ClipWindow) {
    let SourceKind::Clip { stream, seam } = kind else { return };
    if seam.is_some() || window.seam_span(stream.info.duration_sec()).is_none() {
        return;
    }
    match stream.sibling(gpu) {
        Ok((stream, view)) => *seam = Some(Box::new(SeamStream { stream, view })),
        Err(e) => log::warn!("seamless loop: second stream won't open, the loop jumps: {e:#}"),
    }
}

/// What opening an image needs from the GPU: `Copy` + `Sync` (wgpu's
/// `Device`/`Queue` are), so [`ImageSource::open_many`] can open on worker
/// threads.
#[derive(Clone, Copy)]
struct OpenGpu<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    bc_supported: bool,
}

impl<'a> OpenGpu<'a> {
    fn of(gpu: &'a GpuContext) -> Self {
        Self {
            device: &gpu.device,
            queue: &gpu.queue,
            bc_supported: gpu.bc_supported,
        }
    }
}

/// Positional read (`pread` on unix: no shared seek cursor, one syscall).
pub(crate) fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        let mut f = file;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

fn open_still(gpu: OpenGpu<'_>, path: &Path) -> Result<ImageSource> {
    let img = image::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .into_rgba8();
    let (w, h) = img.dimensions();
    let max = gpu.device.limits().max_texture_dimension_2d;
    if w > max || h > max {
        bail!("{} is {w}×{h}, above the GPU's {max} px texture limit", path.display());
    }
    // sRGB format: PNG/JPEG texels are sRGB-encoded, and the composite is
    // linear light — the format decodes on sample, the swapchain re-encodes.
    let texture = gpu.device.create_texture_with_data(
        gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some(&format!("image input [{}]", path.display())),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        img.as_raw(),
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Ok(ImageSource {
        kind: SourceKind::Still { _texture: texture },
        view,
        encoding: ImageEncoding::Rgba,
        size: (w, h),
    })
}

// ---------------------------------------------------------------------------
// MOV / ISO-BMFF sample table
// ---------------------------------------------------------------------------

/// One video sample (= one frame) in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sample {
    pub offset: u64,
    pub size: u32,
    /// Presentation start, in `timescale` ticks.
    pub start: u64,
}

/// What the engine needs from a clip's container: codec, size and where
/// every frame lives. Edit lists are ignored (a clip transcode has none that
/// matter; the clip loops over its full sample table).
#[derive(Debug, Clone)]
pub struct ClipInfo {
    pub fourcc: [u8; 4],
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    /// Sum of all sample durations, in ticks.
    pub duration: u64,
    pub samples: Vec<Sample>,
}

impl ClipInfo {
    pub fn duration_sec(&self) -> f64 {
        self.duration as f64 / self.timescale as f64
    }

    pub fn fps(&self) -> f64 {
        self.samples.len() as f64 / self.duration_sec().max(1e-9)
    }

    /// The stateless C5 playhead: the frame showing at `t` seconds of leg
    /// time, looping. Negative times (reverse rates) wrap the same way.
    pub fn frame_at(&self, t_sec: f64) -> u32 {
        let n = self.samples.len();
        if n <= 1 || self.duration == 0 {
            return 0;
        }
        let ticks = (t_sec * self.timescale as f64).rem_euclid(self.duration as f64) as u64;
        // Last sample whose start ≤ ticks.
        let i = self.samples.partition_point(|s| s.start <= ticks);
        (i.saturating_sub(1)).min(n - 1) as u32
    }

    fn is_dxv(&self) -> bool {
        &self.fourcc == DXV_FOURCC
    }

    /// Blocks per row in a decoded frame: DXV stores `ceil16(w) / 4`, whatever
    /// it shows; a HAP's rows are its width.
    pub fn source_blocks_wide(&self) -> u32 {
        if self.is_dxv() {
            dxv::blocks_wide(self.width)
        } else {
            self.width / 4
        }
    }

    /// Block rows in a decoded frame.
    fn source_block_rows(&self) -> u32 {
        if self.is_dxv() {
            dxv::blocks_high(self.height)
        } else {
            self.height / 4
        }
    }
}

/// The biggest `moov` box read into memory. A real one is a few KB to a few
/// hundred (a 15,693-frame clip's is ~200 KB); anything near this is a
/// corrupt size field, refused before it allocates.
const MAX_MOOV_BYTES: u64 = 256 << 20;

/// The widest / tallest clip the parser accepts (the largest 2D texture any
/// wgpu adapter offers).
const MAX_CLIP_DIM: u32 = 16384;

/// Read the first video track's sample table. Only `moov` is loaded into
/// memory (a few KB); `mdat` is never read here. A malformed or
/// half-written file is an error, never an allocation sized from its data:
/// every table is bounded by its box and every sample by the file.
pub fn read_clip_info(file: &mut File) -> Result<ClipInfo> {
    let (moov, len) = read_moov(file)?;
    let mdia = track(&moov, b"vide")?.ok_or_else(|| anyhow!("no video track"))?;
    parse_video_track(mdia, len)
}

/// A clip's audio track in memory.
pub struct Sound {
    pub rate: u32,
    pub channels: usize,
    /// Interleaved.
    pub samples: Vec<i16>,
}

/// Read the first audio track whole (190 KB a second): 16-bit little-endian PCM, what
/// `wzrd/clips.py` writes. `None` = the clip has no audio track.
pub fn read_sound(path: &Path) -> Result<Option<Sound>> {
    let mut file = File::open(path)?;
    let (moov, len) = read_moov(&mut file)?;
    let Some(mdia) = track(&moov, b"soun")? else { return Ok(None) };
    let stbl = need(need(mdia, b"minf")?, b"stbl")?;
    let entry = need(stbl, b"stsd")?.get(8..).filter(|e| e.len() >= 36).ok_or_else(|| anyhow!("truncated audio sample entry"))?;
    if &entry[4..8] != b"sowt" {
        bail!("its audio is {:?}, not 16-bit PCM: run make_playable on it", String::from_utf8_lossy(&entry[4..8]));
    }
    let channels = u16::from_be_bytes([entry[24], entry[25]]) as usize;
    let rate = be32(entry, 32)? >> 16;
    if channels == 0 || rate == 0 {
        bail!("its audio track has {channels} channels at {rate} Hz");
    }
    let runs = chunk_runs(stbl)?;
    let mut raw = Vec::new();
    for (i, offset) in chunk_offsets(stbl)?.into_iter().enumerate() {
        let bytes = samples_in_chunk(&runs, i as u32 + 1)? as u64 * channels as u64 * 2;
        if offset.checked_add(bytes).is_none_or(|end| end > len) || raw.len() as u64 + bytes > len {
            bail!("its audio runs past the end of the file");
        }
        let at = raw.len();
        raw.resize(at + bytes as usize, 0);
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut raw[at..])?;
    }
    let samples = raw.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
    Ok(Some(Sound { rate, channels, samples }))
}

/// The `moov` box, and the file's length (what every sample must lie inside).
fn read_moov(file: &mut File) -> Result<(Vec<u8>, u64)> {
    let len = file.metadata()?.len();
    let mut pos = 0u64;
    while pos + 8 <= len {
        file.seek(SeekFrom::Start(pos))?;
        let mut hdr = [0u8; 16];
        file.read_exact(&mut hdr[..8])?;
        let size32 = u32::from_be_bytes(hdr[0..4].try_into().unwrap()) as u64;
        let kind: [u8; 4] = hdr[4..8].try_into().unwrap();
        let (size, header) = match size32 {
            1 => {
                file.read_exact(&mut hdr[8..16])?;
                (u64::from_be_bytes(hdr[8..16].try_into().unwrap()), 16)
            }
            0 => (len - pos, 8),
            s => (s, 8),
        };
        let end = pos.checked_add(size).filter(|&end| size >= header && end <= len);
        let Some(end) = end else {
            bail!("malformed box at byte {pos}");
        };
        if &kind == b"moov" {
            if size - header > MAX_MOOV_BYTES {
                bail!("`moov` box of {} bytes — corrupt", size - header);
            }
            let mut moov = vec![0u8; (size - header) as usize];
            file.read_exact(&mut moov)?;
            return Ok((moov, len));
        }
        pos = end;
    }
    bail!("no `moov` box — not a QuickTime/MP4 file")
}

/// Iterate the child boxes of a container payload: (type, payload).
fn boxes(mut data: &[u8]) -> impl Iterator<Item = Result<([u8; 4], &[u8])>> {
    std::iter::from_fn(move || {
        if data.len() < 8 {
            return None;
        }
        let size32 = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[4..8].try_into().unwrap();
        let (size, header) = match size32 {
            1 if data.len() >= 16 => (u64::from_be_bytes(data[8..16].try_into().unwrap()) as usize, 16),
            0 => (data.len(), 8),
            s => (s, 8),
        };
        if size < header || size > data.len() {
            data = &[];
            return Some(Err(anyhow!("malformed {:?} box", String::from_utf8_lossy(&kind))));
        }
        let payload = &data[header..size];
        data = &data[size..];
        Some(Ok((kind, payload)))
    })
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Result<Option<&'a [u8]>> {
    for b in boxes(data) {
        let (k, p) = b?;
        if &k == kind {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

fn need<'a>(data: &'a [u8], kind: &[u8; 4]) -> Result<&'a [u8]> {
    child(data, kind)?.ok_or_else(|| anyhow!("missing `{}` box", String::from_utf8_lossy(kind)))
}

fn be32(d: &[u8], at: usize) -> Result<u32> {
    d.get(at..at + 4)
        .map(|b| u32::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| anyhow!("truncated box"))
}

fn be64(d: &[u8], at: usize) -> Result<u64> {
    d.get(at..at + 8)
        .map(|b| u64::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| anyhow!("truncated box"))
}

/// The `mdia` box of the first track of this kind (`vide`, `soun`).
fn track<'a>(moov: &'a [u8], handler: &[u8; 4]) -> Result<Option<&'a [u8]>> {
    for b in boxes(moov) {
        let (kind, trak) = b?;
        if &kind != b"trak" {
            continue;
        }
        let mdia = need(trak, b"mdia")?;
        let hdlr = need(mdia, b"hdlr")?;
        if hdlr.get(8..12) == Some(handler) {
            return Ok(Some(mdia));
        }
    }
    Ok(None)
}

/// stco / co64: where each chunk starts in the file.
fn chunk_offsets(stbl: &[u8]) -> Result<Vec<u64>> {
    if let Some(stco) = child(stbl, b"stco")? {
        let n = table_len(stco, 8, 4, be32(stco, 4)?, "stco")?;
        (0..n).map(|i| be32(stco, 8 + 4 * i).map(u64::from)).collect()
    } else {
        let co64 = need(stbl, b"co64")?;
        let n = table_len(co64, 8, 8, be32(co64, 4)?, "co64")?;
        (0..n).map(|i| be64(co64, 8 + 8 * i)).collect()
    }
}

/// stsc: run-length (first_chunk, samples_per_chunk).
fn chunk_runs(stbl: &[u8]) -> Result<Vec<(u32, u32)>> {
    let stsc = need(stbl, b"stsc")?;
    (0..table_len(stsc, 8, 12, be32(stsc, 4)?, "stsc")?)
        .map(|i| Ok((be32(stsc, 8 + 12 * i)?, be32(stsc, 12 + 12 * i)?)))
        .collect()
}

/// `chunk_no` counts from 1.
fn samples_in_chunk(runs: &[(u32, u32)], chunk_no: u32) -> Result<u32> {
    let run = runs.iter().rev().find(|(first, _)| *first <= chunk_no);
    run.map(|r| r.1).ok_or_else(|| anyhow!("stsc has no run covering chunk {chunk_no}"))
}

/// Entries a table box can hold: what follows its `header` bytes, `entry`
/// bytes each. A count above that is a lie (or a truncated box).
fn table_len(data: &[u8], header: usize, entry: usize, count: u32, name: &str) -> Result<usize> {
    let count = count as usize;
    if count > data.len().saturating_sub(header) / entry {
        bail!("`{name}` claims {count} entries, its box holds {}", data.len().saturating_sub(header) / entry);
    }
    Ok(count)
}

/// The largest frame packet a clip of this size can carry: two bytes per
/// stored pixel (BC3 is one; a snappy or DXV packet that doesn't compress is
/// a few bytes over its blocks) plus 1 MB of headers. Bounds the per-frame
/// read buffer before anything is allocated for it.
fn max_sample_bytes(width: u32, height: u32) -> u64 {
    let (w, h) = (width.div_ceil(16) as u64 * 16, height.div_ceil(16) as u64 * 16);
    w * h * 2 + (1 << 20)
}

fn parse_video_track(mdia: &[u8], file_len: u64) -> Result<ClipInfo> {
    let mdhd = need(mdia, b"mdhd")?;
    let timescale = match mdhd.first() {
        Some(1) => be32(mdhd, 20)?,
        _ => be32(mdhd, 12)?,
    };
    if timescale == 0 {
        bail!("video track has timescale 0");
    }
    let stbl = need(need(mdia, b"minf")?, b"stbl")?;

    // stsd: the first sample entry carries the codec fourcc and size.
    let stsd = need(stbl, b"stsd")?;
    let entry = stsd.get(8..).ok_or_else(|| anyhow!("truncated stsd"))?;
    if entry.len() < 36 {
        bail!("truncated video sample entry");
    }
    let fourcc: [u8; 4] = entry[4..8].try_into().unwrap();
    let width = u16::from_be_bytes([entry[32], entry[33]]) as u32;
    let height = u16::from_be_bytes([entry[34], entry[35]]) as u32;
    // Above any GPU's texture limit, and a decode buffer sized from it would
    // be gigabytes (`clip_envelope` decodes without a texture to check).
    if width > MAX_CLIP_DIM || height > MAX_CLIP_DIM {
        bail!("clip is {width}×{height}, above the {MAX_CLIP_DIM} px a clip may be");
    }

    // stsz: per-sample sizes.
    let stsz = need(stbl, b"stsz")?;
    let uniform = be32(stsz, 4)?;
    let count = be32(stsz, 8)?;
    let count = if uniform != 0 {
        // No table to bound it: the samples themselves must fit the file.
        if count as u64 * uniform as u64 > file_len {
            bail!("`stsz` claims {count} samples of {uniform} bytes, more than the file's {file_len}");
        }
        count as usize
    } else {
        table_len(stsz, 12, 4, count, "stsz")?
    };
    let sizes: Vec<u32> = if uniform != 0 {
        vec![uniform; count]
    } else {
        (0..count).map(|i| be32(stsz, 12 + 4 * i)).collect::<Result<_>>()?
    };

    // Expand the chunk runs to a per-sample file offset.
    let chunk_offsets = chunk_offsets(stbl)?;
    let runs = chunk_runs(stbl)?;
    let mut offsets: Vec<u64> = Vec::with_capacity(count);
    for (ci, &chunk_off) in chunk_offsets.iter().enumerate() {
        let chunk_no = ci as u32 + 1;
        let per_chunk = samples_in_chunk(&runs, chunk_no)?;
        let mut off = chunk_off;
        for _ in 0..per_chunk {
            let Some(&size) = sizes.get(offsets.len()) else { break };
            // Each frame is read whole into memory: it must lie inside the
            // file (a half-written clip's tail doesn't) and be frame-sized.
            let end = off.checked_add(size as u64).filter(|&end| end <= file_len);
            let Some(end) = end else {
                bail!("sample {} ({size} bytes at byte {off}) runs past the end of the file ({file_len} bytes)", offsets.len());
            };
            if size as u64 > max_sample_bytes(width, height) {
                bail!("sample {} is {size} bytes, far more than a {width}×{height} frame holds", offsets.len());
            }
            offsets.push(off);
            off = end;
        }
    }
    if offsets.len() != count {
        bail!("sample table mismatch: {} offsets for {count} samples", offsets.len());
    }

    // stts: run-length durations → start times.
    let stts = need(stbl, b"stts")?;
    let mut starts: Vec<u64> = Vec::with_capacity(count);
    let mut t = 0u64;
    for i in 0..table_len(stts, 8, 8, be32(stts, 4)?, "stts")? {
        let n = be32(stts, 8 + 8 * i)? as u64;
        let delta = be32(stts, 12 + 8 * i)? as u64;
        // Expand only the samples there are; any run past them still adds
        // its time to the duration, as it always did, in one step.
        let take = n.min((count - starts.len()) as u64);
        for _ in 0..take {
            starts.push(t);
            t = t.saturating_add(delta);
        }
        t = t.saturating_add((n - take).saturating_mul(delta));
    }
    if starts.len() < count {
        bail!("stts covers {} of {count} samples", starts.len());
    }
    if count == 0 {
        bail!("video track has no frames");
    }

    let samples = (0..count)
        .map(|i| Sample {
            offset: offsets[i],
            size: sizes[i],
            start: starts[i],
        })
        .collect();
    Ok(ClipInfo {
        fourcc,
        width,
        height,
        timescale,
        duration: t.max(1),
        samples,
    })
}

// ---------------------------------------------------------------------------
// Clip frames
// ---------------------------------------------------------------------------

/// DXV3's sample-entry fourcc (`dxv.rs` reads its frames).
const DXV_FOURCC: &[u8; 4] = b"DXD3";

/// The BC texture layouts clip frames carry (HAP spec "texture format" nibble;
/// a playable DXV is always BC1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockFormat {
    /// `Hap1` — RGB DXT1.
    Bc1,
    /// `Hap5` — RGBA DXT5 (HAP Alpha).
    Bc3,
    /// `HapY` — scaled YCoCg DXT5 (HAP Q).
    Bc3YCoCg,
}

impl BlockFormat {
    fn from_fourcc(f: &[u8; 4]) -> Result<Self> {
        Ok(match f {
            b"Hap1" | DXV_FOURCC => BlockFormat::Bc1,
            b"Hap5" => BlockFormat::Bc3,
            b"HapY" => BlockFormat::Bc3YCoCg,
            b"HapM" | b"HapA" | b"Hap7" => bail!(
                "HAP variant {:?} is not supported (use plain HAP or HAP Q)",
                String::from_utf8_lossy(f)
            ),
            other => bail!(
                "codec {:?} is not HAP or DXV — make it playable first (the MCP `make_playable` tool)",
                String::from_utf8_lossy(other)
            ),
        })
    }

    fn from_nibble(n: u8) -> Option<Self> {
        match n {
            0xB => Some(BlockFormat::Bc1),
            0xE => Some(BlockFormat::Bc3),
            0xF => Some(BlockFormat::Bc3YCoCg),
            _ => None,
        }
    }

    /// Bytes per 4×4 block.
    pub fn block_bytes(self) -> u32 {
        match self {
            BlockFormat::Bc1 => 8,
            BlockFormat::Bc3 | BlockFormat::Bc3YCoCg => 16,
        }
    }

    fn texture_format(self) -> wgpu::TextureFormat {
        match self {
            // sRGB-encoded colour → the format decodes to linear on sample.
            BlockFormat::Bc1 => wgpu::TextureFormat::Bc1RgbaUnormSrgb,
            BlockFormat::Bc3 => wgpu::TextureFormat::Bc3RgbaUnormSrgb,
            // YCoCg isn't colour yet — raw channels; `sample_image`
            // converts, then decodes sRGB itself.
            BlockFormat::Bc3YCoCg => wgpu::TextureFormat::Bc3RgbaUnorm,
        }
    }

    fn encoding(self) -> ImageEncoding {
        match self {
            BlockFormat::Bc3YCoCg => ImageEncoding::YCoCg,
            _ => ImageEncoding::Rgba,
        }
    }
}

/// Parse a HAP section header: (payload offset, payload length, type byte).
fn section(data: &[u8]) -> Result<(usize, usize, u8)> {
    if data.len() < 4 {
        bail!("truncated HAP section header");
    }
    let size = u32::from_le_bytes([data[0], data[1], data[2], 0]) as usize;
    let kind = data[3];
    let (start, size) = if size == 0 {
        if data.len() < 8 {
            bail!("truncated HAP extended section header");
        }
        (8, u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize)
    } else {
        (4, size)
    };
    if start + size > data.len() {
        bail!("HAP section overruns the frame ({} > {})", start + size, data.len());
    }
    Ok((start, size, kind))
}

/// Decode one frame of `info`'s clip into raw BC blocks (`out` is resized to
/// fit). Returns the frame's texture format; the caller checks it against the
/// clip's and the byte count against the clip size.
pub fn decode_frame(info: &ClipInfo, frame: &[u8], out: &mut Vec<u8>) -> Result<BlockFormat> {
    if info.is_dxv() {
        dxv::decode_frame(frame, info.width, info.height, out)?;
        return Ok(BlockFormat::Bc1);
    }
    let blocks = info.source_blocks_wide() as usize * info.source_block_rows() as usize;
    decode_hap(frame, blocks, out)
}

/// Read frame `index` of `info`'s clip from `file` and [`decode_frame`] it.
/// `raw` takes the packet; both buffers are reused frame to frame.
pub fn read_frame(info: &ClipInfo, file: &File, index: u32, raw: &mut Vec<u8>, blocks: &mut Vec<u8>) -> Result<BlockFormat> {
    let s = info.samples[index as usize];
    raw.resize(s.size as usize, 0);
    read_at(file, s.offset, raw)?;
    decode_frame(info, raw, blocks)
}

/// A decoded frame fits the clip it came from: the track's format, and the
/// bytes its size stores. A file that lies about either fails by name.
fn check_decoded(got: BlockFormat, format: BlockFormat, bytes: usize, layout: Layout) -> Result<()> {
    let expected = layout.source_bytes();
    if got != format || bytes != expected {
        bail!("decodes to {got:?} / {bytes} bytes, the track declares {format:?} / {expected}");
    }
    Ok(())
}

/// `blocks` = the BC blocks the clip's frame stores: a frame whose snappy
/// header claims more bytes than that is refused before `out` grows.
fn decode_hap(frame: &[u8], blocks: usize, out: &mut Vec<u8>) -> Result<BlockFormat> {
    let (start, size, kind) = section(frame)?;
    let payload = &frame[start..start + size];
    let format = BlockFormat::from_nibble(kind & 0x0F)
        .ok_or_else(|| anyhow!("unsupported HAP texture format 0x{:X}", kind & 0x0F))?;
    let max = blocks * format.block_bytes() as usize;
    match kind >> 4 {
        0xA => {
            out.clear();
            out.extend_from_slice(payload);
        }
        0xB => {
            let n = snap::raw::decompress_len(payload).context("snappy header")?;
            if n > max {
                bail!("HAP frame decompresses to {n} bytes, the clip's frame holds {max}");
            }
            out.resize(n, 0);
            snap::raw::Decoder::new().decompress(payload, out).context("snappy decompress")?;
        }
        0xC => decode_chunked(payload, max, out)?,
        c => bail!("unsupported HAP compressor 0x{c:X}"),
    }
    Ok(format)
}

/// The "complex" HAP layout: a decode-instructions container (chunk
/// compressor table, chunk size table, optional offset table), then the
/// chunks. Each chunk decompresses into the next run of the output.
fn decode_chunked(payload: &[u8], max: usize, out: &mut Vec<u8>) -> Result<()> {
    let (start, size, kind) = section(payload)?;
    if kind != 0x01 {
        bail!("HAP chunked frame: expected a decode-instructions container, got 0x{kind:02X}");
    }
    let instructions = &payload[start..start + size];
    let data = &payload[start + size..];

    let mut compressors: &[u8] = &[];
    let mut sizes: Vec<usize> = Vec::new();
    let mut offsets: Option<Vec<usize>> = None;
    let mut rest = instructions;
    while !rest.is_empty() {
        let (s, n, k) = section(rest)?;
        let body = &rest[s..s + n];
        match k {
            0x02 => compressors = body,
            0x03 => {
                sizes = body
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
                    .collect()
            }
            0x04 => {
                offsets = Some(
                    body.chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
                        .collect(),
                )
            }
            _ => {} // unknown instruction sections are skippable by spec
        }
        rest = &rest[s + n..];
    }
    if compressors.len() != sizes.len() || sizes.is_empty() {
        bail!(
            "HAP chunked frame: {} compressors vs {} chunk sizes",
            compressors.len(),
            sizes.len()
        );
    }
    if offsets.as_ref().is_some_and(|o| o.len() != sizes.len()) {
        bail!("HAP chunked frame: an offset table that doesn't match its {} chunks", sizes.len());
    }
    // Each chunk's bytes: at its offset when the frame has a table, else right
    // after the previous chunk.
    let (sizes, offsets) = (&sizes, &offsets);
    let chunks = || {
        let mut cursor = 0usize;
        (0..sizes.len()).map(move |i| {
            let off = offsets.as_ref().map_or(cursor, |o| o[i]);
            cursor = off + sizes[i];
            data.get(off..cursor).ok_or_else(|| anyhow!("HAP chunk {i} overruns the frame"))
        })
    };
    // Size `out` once for the whole frame, then decompress every chunk in
    // place: `out` keeps the previous frame's length, so a same-size frame
    // resizes for free — clearing and growing it chunk by chunk would
    // zero-fill the whole frame before each decode.
    let mut total = 0usize;
    for (c, &comp) in chunks().zip(compressors) {
        let c = c?;
        total += match comp {
            0x0A => c.len(),
            0x0B => snap::raw::decompress_len(c).context("snappy header")?,
            c => bail!("unsupported HAP chunk compressor 0x{c:02X}"),
        };
        if total > max {
            bail!("HAP chunked frame decompresses to over {max} bytes, all the clip's frame holds");
        }
    }
    out.resize(total, 0);
    let mut at = 0usize;
    let mut snappy = snap::raw::Decoder::new();
    for (c, &comp) in chunks().zip(compressors) {
        let c = c?;
        let n = match comp {
            0x0A => {
                out[at..at + c.len()].copy_from_slice(c);
                c.len()
            }
            _ => {
                let n = snap::raw::decompress_len(c).context("snappy header")?;
                snappy
                    .decompress(c, &mut out[at..at + n])
                    .context("snappy decompress")?
            }
        };
        at += n;
    }
    out.truncate(at);
    Ok(())
}

// ---------------------------------------------------------------------------
// Clip stream: decode thread + staging ring
// ---------------------------------------------------------------------------

/// Render thread → decoder: "this frame is wanted now; prefetch along
/// `step`" (signed frames per render frame, |step| ≥ 1).
#[derive(Debug, Clone, Copy)]
struct Want {
    frame: u32,
    step: i32,
    /// `[lo, hi)`: the frames the layer plays; prefetch wraps inside them.
    window: (u32, u32),
}

/// Decoder → render thread: slot `slot` holds frame `frame`, unmapped.
#[derive(Debug, Clone, Copy)]
struct Ready {
    slot: usize,
    frame: u32,
}

/// Geometry of one staged frame: BC block rows padded to the copy pitch. The
/// decoded frame may hold more than the texture shows (a DXV stores
/// `ceil16(w) × ceil16(h)`; the texture is its top-left `ceil4(w) × ceil4(h)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    /// Texture size in pixels: multiples of 4.
    width: u32,
    height: u32,
    row_bytes: usize,
    padded_row_bytes: usize,
    block_rows: usize,
    source_row_bytes: usize,
    source_rows: usize,
}

impl Layout {
    fn of(info: &ClipInfo, format: BlockFormat) -> Result<Self> {
        let (w, h) = (info.width, info.height);
        if w == 0 || h == 0 {
            bail!("clip is {w}×{h}");
        }
        if !info.is_dxv() && (w % 4 != 0 || h % 4 != 0) {
            bail!("HAP clip is {w}×{h}; both dimensions must be multiples of 4 (BC blocks)");
        }
        let (width, height) = (w.div_ceil(4) * 4, h.div_ceil(4) * 4);
        let block = format.block_bytes() as usize;
        let row_bytes = (width / 4) as usize * block;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        Ok(Self {
            width,
            height,
            row_bytes,
            padded_row_bytes: row_bytes.div_ceil(align) * align,
            block_rows: (height / 4) as usize,
            source_row_bytes: info.source_blocks_wide() as usize * block,
            source_rows: info.source_block_rows() as usize,
        })
    }

    fn slot_bytes(&self) -> u64 {
        (self.padded_row_bytes * self.block_rows) as u64
    }

    /// What a decoded frame must add up to.
    fn source_bytes(&self) -> usize {
        self.source_row_bytes * self.source_rows
    }
}

struct ClipStream {
    /// The file, its name and format: what a sibling stream ([`Self::sibling`]) opens.
    path: PathBuf,
    label: String,
    format: BlockFormat,
    info: Arc<ClipInfo>,
    texture: wgpu::Texture,
    layout: Layout,
    /// Shared with the decode thread (which writes them while mapped).
    slots: Arc<Vec<wgpu::Buffer>>,
    want_tx: Sender<Want>,
    ready_rx: Receiver<Ready>,
    /// Cloned into each `map_async` callback to hand a slot back.
    free_tx: Sender<usize>,
    /// Ready slots the render thread holds, not yet uploaded.
    ready: Vec<Ready>,
    /// Slots consumed (or gone stale) this frame — re-mapped after submit.
    recycle: Vec<usize>,
    /// Frame currently in the texture (counting `first_upload`, which the
    /// next `encode_upload` puts there before anything samples it).
    current: Option<u32>,
    /// The staging slot holding the frame opened on, not yet copied.
    first_upload: Option<usize>,
    last_want: Option<(u32, i32, (u32, u32))>,
    /// Previous call's playhead, to estimate frames per render frame.
    prev_playhead: Option<f64>,
    /// The last [`STEP_HISTORY`] playhead advances (clip frames per render
    /// frame, signed), newest at `step_i - 1`; the prefetch stride is their
    /// median, so one hitch (or a stream waking from idle) doesn't send the
    /// decoder off prefetching at a stride of 2+ for nothing.
    steps: [f64; STEP_HISTORY],
    step_i: usize,
    /// Perf-monitor PM1: decode ms (written by the decoder), stale frames
    /// + ready-queue depth (written here).
    stats: Arc<ClipStats>,
}

fn open_clip(gpu: OpenGpu<'_>, path: &Path, playhead_sec: f64, window: ClipWindow) -> Result<ImageSource> {
    if !gpu.bc_supported {
        bail!(
            "this GPU adapter has no BC texture compression \
             (TEXTURE_COMPRESSION_BC), so clips can't play here"
        );
    }
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let info = read_clip_info(&mut file).with_context(|| format!("reading {}", path.display()))?;
    let format = BlockFormat::from_fourcc(&info.fourcc)?;
    let layout = Layout::of(&info, format)?;
    let (w, h) = (layout.width, layout.height);
    let max = gpu.device.limits().max_texture_dimension_2d;
    if w > max || h > max {
        bail!("clip is {w}×{h}, above the GPU's {max} px texture limit");
    }

    // Decode the playhead frame here, synchronously: a file that isn't
    // what it says (or is corrupt) fails the open with a named error instead
    // of playing black forever, and the texture starts on the right frame —
    // no black first frame, no flash of frame 0 before the decoder lands.
    let start = info.frame_at(window.map(playhead_sec, info.duration_sec()));
    let (mut raw, mut blocks) = (Vec::new(), Vec::new());
    read_frame(&info, &file, start, &mut raw, &mut blocks)
        .and_then(|got| check_decoded(got, format, blocks.len(), layout))
        .with_context(|| format!("frame {start} of {}", path.display()))?;

    let label = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let (stream, view) = start_stream(gpu, path, file, Arc::new(info), format, layout, label, Some(start), raw, blocks)?;
    log::info!(
        "opened clip {}: {w}×{h} {} {:?}, {} frames @ {:.2} fps",
        stream.label,
        String::from_utf8_lossy(&stream.info.fourcc),
        format,
        stream.info.samples.len(),
        stream.info.fps()
    );
    let mut kind = SourceKind::Clip { stream: Box::new(stream), seam: None };
    open_seam(&mut kind, gpu, window);
    Ok(ImageSource { kind, view, encoding: format.encoding(), size: (w, h) })
}

/// A running stream over `file`: its frame texture (and the view bind groups
/// read), its staging ring and its decode thread. `first` = the frame already
/// decoded into `blocks`, staged so the texture holds it after the first
/// upload; without one the texture stays empty until the decoder delivers the
/// first want (`current` is `None` until then, so nothing samples it).
#[allow(clippy::too_many_arguments)]
fn start_stream(
    gpu: OpenGpu<'_>,
    path: &Path,
    file: File,
    info: Arc<ClipInfo>,
    format: BlockFormat,
    layout: Layout,
    label: String,
    first: Option<u32>,
    raw: Vec<u8>,
    blocks: Vec<u8>,
) -> Result<(ClipStream, wgpu::TextureView)> {
    let (w, h) = (layout.width, layout.height);
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&format!("clip frame [{label}]")),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: format.texture_format(),
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    // Every slot starts mapped. The first frame goes up through slot 0 —
    // copied by the stream's first `encode_upload`, which every composite
    // that samples it is preceded by — not `queue.write_texture`: that
    // serializes on the queue (≈ 0.3 ms per 1080p clip, with multi-ms
    // spikes), which made parallel opens queue up behind each other. The
    // other slots start free (owned by the decoder).
    let slots: Vec<wgpu::Buffer> = (0..RING_SLOTS)
        .map(|i| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("clip staging [{label} #{i}]")),
                size: layout.slot_bytes(),
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        })
        .collect();
    // A slot unmapped here holds a frame for the render thread; the others stay
    // mapped and go to the decoder.
    let first_upload = first.map(|_| {
        write_slot(&slots[FIRST_SLOT], &blocks, layout);
        slots[FIRST_SLOT].unmap();
        FIRST_SLOT
    });
    let slots = Arc::new(slots);

    let (want_tx, want_rx) = crossbeam_channel::bounded::<Want>(8);
    let (ready_tx, ready_rx) = crossbeam_channel::bounded::<Ready>(RING_SLOTS);
    let (free_tx, free_rx) = crossbeam_channel::bounded::<usize>(RING_SLOTS);
    for i in (0..RING_SLOTS).filter(|&i| Some(i) != first_upload) {
        free_tx.send(i).expect("fresh channel");
    }
    let mut in_flight = [None; RING_SLOTS];
    if let Some(slot) = first_upload {
        in_flight[slot] = first;
    }

    let stats = ClipStats::register(label.clone());
    let decoder = Decoder {
        info: Arc::clone(&info),
        file,
        format,
        layout,
        slots: Arc::clone(&slots),
        want_rx,
        ready_tx,
        free_rx,
        in_flight,
        // The texture already holds `first`: a first want for it decodes
        // nothing.
        want_frame: first,
        served: first,
        raw,
        blocks,
        label: label.clone(),
        errors: 0,
        stats: Arc::clone(&stats),
        cpu: ThreadCpu::register(format!("clip-decode:{label}")),
    };
    std::thread::Builder::new()
        .name(format!("clip-decode:{label}"))
        .spawn(move || decoder.run())
        .context("spawning clip decode thread")?;

    let stream = ClipStream {
        path: path.to_path_buf(),
        label,
        format,
        info,
        texture,
        layout,
        slots,
        want_tx,
        ready_rx,
        free_tx,
        ready: Vec::with_capacity(RING_SLOTS),
        recycle: Vec::with_capacity(RING_SLOTS),
        current: first,
        first_upload,
        last_want: None,
        prev_playhead: None,
        steps: [0.0; STEP_HISTORY],
        step_i: 0,
        stats,
    };
    Ok((stream, view))
}

/// Copy BC block rows into a mapped staging slot at the padded pitch.
fn write_slot(slot: &wgpu::Buffer, blocks: &[u8], layout: Layout) {
    let mut view = slot
        .slice(..)
        .get_mapped_range_mut()
        .expect("staging slot is mapped");
    for (at, len, from) in slot_copies(blocks.len(), layout) {
        view.slice(at..at + len).copy_from_slice(&blocks[from..from + len]);
    }
}

/// The `(slot offset, length, source offset)` runs that stage a decoded frame
/// of `blocks` bytes: one run when the source is exactly the slot, else each
/// row's prefix from the source stride, stopping at the texture's rows.
fn slot_copies(blocks: usize, l: Layout) -> impl Iterator<Item = (usize, usize, usize)> {
    let whole = l.row_bytes == l.padded_row_bytes
        && l.source_row_bytes == l.row_bytes
        && l.source_rows == l.block_rows;
    let (runs, len) = if whole {
        (1, blocks)
    } else {
        (l.block_rows.min(blocks / l.source_row_bytes.max(1)), l.row_bytes)
    };
    (0..runs).map(move |row| (row * l.padded_row_bytes, len, row * l.source_row_bytes))
}

/// `shown` is close enough to `wanted` (frames of an `n`-frame loop) to
/// present: within four render frames of playhead advance (`step_frames`
/// per frame), at least four clip frames, either way round the loop — so a
/// decoder a few frames behind, or a rate flipping direction, never reads
/// as stale, while a stream that sat idle for a while does.
fn near_playhead(shown: u32, wanted: u32, n: u32, step_frames: f64) -> bool {
    let d = ahead(shown, wanted, 1, n);
    let tolerance = (4.0 * step_frames.abs()).ceil().max(4.0) as u32;
    d.min(n.max(1) - d) <= tolerance
}

/// Playhead advances the prefetch stride is the median of: one outlier
/// (a hitch, a stream waking from idle) is ignored, a real rate change
/// lands within two render frames.
const STEP_HISTORY: usize = 3;

/// The prefetch stride (signed clip frames per render frame, |step| ≥ 1)
/// from the last advances in `steps` (`filled` written so far, ring order).
fn prefetch_step(steps: &[f64; STEP_HISTORY], filled: usize) -> i32 {
    let s = match filled {
        0 => return 1,
        // Fewer than three: the newest.
        1 | 2 => steps[(filled - 1) % STEP_HISTORY],
        _ => {
            let [a, b, c] = *steps;
            a.min(b).max(a.max(b).min(c))
        }
    };
    // Biased down: a 30 fps clip at 24 Hz on a 60 Hz display advances 1, 1.5,
    // 1, 1.5 frames (the 1.5 reads up to ~1.65 with timing jitter). Stride 1
    // holds both next frames; stride 2 skips the one it needs next.
    let r = (s.abs() + 0.25).floor() as i32 * if s < 0.0 { -1 } else { 1 };
    match r {
        0 if s < 0.0 => -1,
        0 => 1,
        r => r,
    }
}

/// Forward distance from `a` to `b` along `dir` (±1), modulo `n`.
fn ahead(a: u32, b: u32, dir: i32, n: u32) -> u32 {
    let n = n.max(1) as i64;
    let d = if dir >= 0 {
        b as i64 - a as i64
    } else {
        a as i64 - b as i64
    };
    d.rem_euclid(n) as u32
}

impl ClipStream {
    /// Encode the copy of staging slot `slot` into the texture.
    fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.slots[slot],
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.layout.padded_row_bytes as u32),
                    rows_per_image: Some(self.layout.block_rows as u32),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.layout.width,
                height: self.layout.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// A second stream over the same file, starting empty (a seamless loop's
    /// head, [`SourceKind::Clip`]'s `seam`).
    fn sibling(&self, gpu: OpenGpu<'_>) -> Result<(ClipStream, wgpu::TextureView)> {
        let file = File::open(&self.path).with_context(|| format!("opening {}", self.path.display()))?;
        let label = format!("{} (seam)", self.label);
        start_stream(gpu, &self.path, file, Arc::clone(&self.info), self.format, self.layout, label, None, Vec::new(), Vec::new())
    }

    /// The texture holds (close to) the frame at `playhead_sec` in a loop over `frames`.
    fn shows(&self, playhead_sec: f64, step_sec: f64, (lo, hi): (u32, u32)) -> bool {
        self.current
            .is_some_and(|cur| near_playhead(cur, self.info.frame_at(playhead_sec), hi - lo, step_sec * self.info.fps()))
    }

    fn gpu_bytes(&self) -> u64 {
        crate::perf::texture_bytes(&self.texture) + self.slots.iter().map(|b| b.size()).sum::<u64>()
    }

    /// One frame of the stream: ask for the playhead frame, then with an
    /// `encoder` upload the best ready frame; without one (a fed, unrendered
    /// frame) keep it queued and only drop what can never show. `[lo, hi)` =
    /// the frames it loops over ([`ClipWindow::frames`]).
    fn advance(&mut self, mut encoder: Option<&mut wgpu::CommandEncoder>, playhead_sec: f64, (lo, hi): (u32, u32)) {
        // The frame the clip opened on, staged at open: always first, so a
        // newer frame chosen below lands on top of it.
        if let Some(enc) = encoder.as_deref_mut() {
            if let Some(slot) = self.first_upload.take() {
                self.encode_copy(enc, slot);
                self.recycle.push(slot);
            }
        }
        let n = hi - lo; // distances wrap inside the window: its seam is a loop seam
        let wanted = self.info.frame_at(playhead_sec);

        // Frames advanced per render frame (signed), for the prefetch stride.
        if let Some(prev) = self.prev_playhead {
            self.steps[self.step_i % STEP_HISTORY] = (playhead_sec - prev) * self.info.fps();
            self.step_i += 1;
        }
        self.prev_playhead = Some(playhead_sec);
        let step = prefetch_step(&self.steps, self.step_i);
        let dir = step.signum();
        if self.last_want != Some((wanted, step, (lo, hi))) {
            // Bounded and never awaited: a full queue just means the
            // decoder hasn't drained the older wants yet, and only the
            // newest one matters to it.
            if self.want_tx.try_send(Want { frame: wanted, step, window: (lo, hi) }).is_ok() {
                self.last_want = Some((wanted, step, (lo, hi)));
            }
        }

        while let Ok(r) = self.ready_rx.try_recv() {
            self.ready.push(r);
        }
        // Frames prefetched before a trim edit are never wanted again.
        let recycle = &mut self.recycle;
        self.ready.retain(|r| {
            let inside = (lo..hi).contains(&r.frame);
            if !inside {
                recycle.push(r.slot);
            }
            inside
        });
        if self.ready.is_empty() || self.current == Some(wanted) {
            if encoder.is_some() {
                self.note_frame(wanted);
            }
            return;
        }

        // Window of frames at/after `wanted` worth holding on to.
        let window = (RING_SLOTS as u32) * step.unsigned_abs().max(1);
        let mut best: Option<(usize, u32)> = None; // (index in ready, distance to wanted)
        for (i, r) in self.ready.iter().enumerate() {
            let fwd = ahead(wanted, r.frame, dir, n);
            if fwd == 0 {
                best = Some((i, 0));
                break;
            }
            if fwd < window {
                continue; // prefetched future frame — keep
            }
            // Behind `wanted`: a candidate if newer than what's on screen.
            let behind = ahead(r.frame, wanted, dir, n);
            let newer = match self.current {
                Some(c) => ahead(c, r.frame, dir, n) > 0 && ahead(c, r.frame, dir, n) <= ahead(c, wanted, dir, n),
                None => true,
            };
            if newer && best.is_none_or(|(_, d)| behind < d) {
                best = Some((i, behind));
            }
        }

        let chosen = best.map(|(i, _)| self.ready[i]);
        let Some(encoder) = encoder else {
            // Fed, not rendered: the texture is untouched, so the best frame
            // stays queued for the next render; every other frame behind
            // the playhead can never show and goes back to the decoder.
            let recycle = &mut self.recycle;
            self.ready.retain(|r| {
                let keep = chosen.map(|c| c.slot) == Some(r.slot) || ahead(wanted, r.frame, dir, n) < window;
                if !keep {
                    recycle.push(r.slot);
                }
                keep
            });
            self.stats.set_queue(self.ready.len());
            return;
        };
        if let Some(c) = chosen {
            self.encode_copy(encoder, c.slot);
            self.current = Some(c.frame);
        }
        // Recycle the uploaded slot and every slot that is now behind the
        // screen; keep only prefetched future frames.
        let current = self.current;
        let recycle = &mut self.recycle;
        self.ready.retain(|r| {
            let keep = Some(r.frame) != current
                && chosen.map(|c| c.slot) != Some(r.slot)
                && ahead(wanted, r.frame, dir, n) < window;
            if !keep {
                recycle.push(r.slot);
            }
            keep
        });
        self.note_frame(wanted);
    }

    /// Perf: after this frame's upload decision. The playhead wanted
    /// `wanted` and the texture holds something else → stale (the decoder
    /// fell behind). A native-rate repeat — a 30 fps clip on a 60 Hz engine
    /// wanting the same frame twice — has `current == wanted`, so it never
    /// counts. Nothing on screen yet (first frame in flight) isn't stale
    /// either.
    fn note_frame(&self, wanted: u32) {
        self.stats.set_queue(self.ready.len());
        if self.current.is_some_and(|c| c != wanted) {
            self.stats.mark_stale();
        }
    }

    /// Re-map consumed slots; each callback hands its slot back to the
    /// decoder. Must run after the submit that carries their copies.
    fn recycle(&mut self) {
        for slot in self.recycle.drain(..) {
            let tx = self.free_tx.clone();
            self.slots[slot]
                .slice(..)
                .map_async(wgpu::MapMode::Write, move |res| {
                    if res.is_ok() {
                        let _ = tx.try_send(slot);
                    }
                });
        }
    }
}

struct Decoder {
    info: Arc<ClipInfo>,
    file: File,
    format: BlockFormat,
    layout: Layout,
    slots: Arc<Vec<wgpu::Buffer>>,
    want_rx: Receiver<Want>,
    ready_tx: Sender<Ready>,
    free_rx: Receiver<usize>,
    /// Frame held by each slot while it is not free (decoded and with the
    /// render thread, or in transit back).
    in_flight: [Option<u32>; RING_SLOTS],
    /// Frame of the newest want.
    want_frame: Option<u32>,
    /// The want frame has gone to the render thread already (a `Ready` for
    /// it was sent, or it was in flight when the want arrived). The render
    /// thread asks again only when its playhead moves to another frame, so
    /// once its slot comes back the frame must not be decoded again — at a
    /// 30 fps clip on a 60 Hz output that re-decode used to double the
    /// decode work, every frame thrown away.
    served: Option<u32>,
    raw: Vec<u8>,
    blocks: Vec<u8>,
    label: String,
    errors: u32,
    stats: Arc<ClipStats>,
    cpu: ThreadCpu,
}

impl Decoder {
    fn run(self) {
        let label = self.label.clone();
        self.run_loop();
        log::debug!("clip {label}: decode thread exited (stream closed)");
    }

    /// A want arrived. A new frame resets `served` — unless that frame is
    /// already in flight, which serves it.
    fn take_want(&mut self, w: Want, want: &mut Option<Want>) {
        if self.want_frame != Some(w.frame) {
            self.want_frame = Some(w.frame);
            self.served = self.in_flight.contains(&Some(w.frame)).then_some(w.frame);
        }
        *want = Some(w);
    }

    fn run_loop(mut self) {
        let mut free: Vec<usize> = Vec::with_capacity(RING_SLOTS);
        let mut returned: Option<usize> = None;
        let mut want: Option<Want> = None;
        let (want_rx, free_rx) = (self.want_rx.clone(), self.free_rx.clone());
        loop {
            // Block until there is something to do: a new want, or a slot
            // coming back. Dropping the stream disconnects `want_rx`, which
            // wakes this and exits — no timeout needed.
            crossbeam_channel::select! {
                recv(want_rx) -> w => match w {
                    Ok(w) => self.take_want(w, &mut want),
                    Err(_) => return, // stream dropped
                },
                recv(free_rx) -> s => returned = s.ok(),
            }
            self.cpu.tick();
            // Wants before returned slots: the render thread sends the want
            // for a frame before it consumes that frame's slot, so a slot
            // coming back must not make a just-consumed frame look unserved.
            loop {
                match want_rx.try_recv() {
                    Ok(w) => self.take_want(w, &mut want),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
            let back = returned.take().into_iter().chain(std::iter::from_fn(|| free_rx.try_recv().ok()));
            for s in back {
                self.in_flight[s] = None;
                free.push(s);
            }
            let Some(w) = want else { continue };

            let (lo, hi) = (w.window.0 as i64, w.window.1 as i64);
            for k in 0..(RING_SLOTS as i64 - 1) {
                if free.is_empty() {
                    break;
                }
                let frame = (lo + (w.frame as i64 - lo + k * w.step as i64).rem_euclid(hi - lo)) as u32;
                if (k == 0 && self.served == Some(frame)) || self.in_flight.contains(&Some(frame)) {
                    continue;
                }
                let slot = free.pop().expect("checked non-empty");
                let started = std::time::Instant::now();
                match self.decode_into(frame, slot) {
                    Ok(()) => {
                        self.stats.record_decode(started.elapsed());
                        self.in_flight[slot] = Some(frame);
                        if k == 0 {
                            self.served = Some(frame);
                        }
                        if self.ready_tx.send(Ready { slot, frame }).is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        free.push(slot);
                        self.errors += 1;
                        if self.errors <= 3 {
                            log::warn!("clip {}: frame {frame} skipped: {e:#}", self.label);
                        }
                        break;
                    }
                }
            }
        }
    }

    fn decode_into(&mut self, frame: u32, slot: usize) -> Result<()> {
        let got = read_frame(&self.info, &self.file, frame, &mut self.raw, &mut self.blocks)?;
        check_decoded(got, self.format, self.blocks.len(), self.layout)?;
        let buf = &self.slots[slot];
        write_slot(buf, &self.blocks, self.layout);
        buf.unmap();
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
    }

    /// Fixtures: `ffmpeg -f lavfi -i testsrc2=size=64x32:rate=4:duration=2
    /// -c:v hap -format <hap|hap_q> [-chunks 3] [-compressor none]` —
    /// 8 frames each.
    #[test]
    fn reads_sample_tables_and_decodes_every_variant() {
        for (name, fourcc, format) in [
            ("hap.mov", b"Hap1", BlockFormat::Bc1),
            ("hap_q.mov", b"HapY", BlockFormat::Bc3YCoCg),
            ("hap_chunks.mov", b"Hap1", BlockFormat::Bc1),
            ("hap_raw.mov", b"Hap1", BlockFormat::Bc1),
        ] {
            let mut f = File::open(fixture(name)).unwrap();
            let info = read_clip_info(&mut f).unwrap();
            assert_eq!(&info.fourcc, fourcc, "{name}");
            assert_eq!((info.width, info.height), (64, 32), "{name}");
            assert_eq!(info.samples.len(), 8, "{name}");
            assert!((info.duration_sec() - 2.0).abs() < 1e-6, "{name}");
            assert!((info.fps() - 4.0).abs() < 1e-6, "{name}");
            let (mut raw, mut blocks) = (Vec::new(), Vec::new());
            for i in 0..info.samples.len() as u32 {
                let got = read_frame(&info, &f, i, &mut raw, &mut blocks).unwrap();
                assert_eq!(got, format, "{name}");
                assert_eq!(blocks.len(), (16 * 8 * format.block_bytes()) as usize, "{name}");
            }
        }
    }

    #[test]
    fn chunked_and_plain_decode_to_the_same_blocks() {
        let decode_all = |name: &str| {
            let mut f = File::open(fixture(name)).unwrap();
            let info = read_clip_info(&mut f).unwrap();
            let (mut out, mut raw, mut blocks) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..info.samples.len() as u32 {
                read_frame(&info, &f, i, &mut raw, &mut blocks).unwrap();
                out.extend_from_slice(&blocks);
            }
            out
        };
        let plain = decode_all("hap.mov");
        assert_eq!(plain, decode_all("hap_chunks.mov"));
        assert_eq!(plain, decode_all("hap_raw.mov"));
    }

    /// A chunked frame whose offset table is shorter than its chunk table is a
    /// corrupt file: an error, not a panic on whichever thread opened it.
    #[test]
    fn a_short_chunk_offset_table_is_an_error() {
        let section = |kind: u8, body: &[u8]| {
            let mut s = (body.len() as u32).to_le_bytes()[..3].to_vec();
            s.push(kind);
            s.extend_from_slice(body);
            s
        };
        let frame = |offsets: &[u32]| {
            let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
            let mut instructions = section(0x02, &[0x0A, 0x0A]);
            instructions.extend(section(0x03, &words(&[4, 4])));
            instructions.extend(section(0x04, &words(offsets)));
            let mut payload = section(0x01, &instructions);
            payload.extend(1..=8u8);
            payload
        };
        let mut out = Vec::new();
        decode_chunked(&frame(&[0, 4]), usize::MAX, &mut out).unwrap();
        assert_eq!(out, (1..=8u8).collect::<Vec<_>>());
        assert!(decode_chunked(&frame(&[0]), usize::MAX, &mut out).is_err());
    }

    /// A crafted QuickTime file: `mdat` (the sample bytes) then a `moov`
    /// whose tables come from `t`. Lets each test corrupt one field.
    struct Mov {
        width: u16,
        height: u16,
        /// `stsz` (uniform, count, per-sample sizes).
        stsz: (u32, u32, Vec<u32>),
        /// `stco` (claimed count, offsets into the file).
        stco: (u32, Vec<u32>),
        /// `stts` runs (count, delta).
        stts: Vec<(u32, u32)>,
        mdat: Vec<u8>,
    }

    fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut b = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        b.extend_from_slice(kind);
        b.extend_from_slice(payload);
        b
    }

    impl Mov {
        /// Two 16-byte HAP samples, 8×8 @ 2 fps: parses.
        fn good() -> Self {
            Self {
                width: 8,
                height: 8,
                stsz: (0, 2, vec![16, 16]),
                stco: (1, vec![8]),
                stts: vec![(2, 1)],
                mdat: vec![0; 32],
            }
        }

        fn bytes(&self) -> Vec<u8> {
            let be = |v: &[u32]| v.iter().flat_map(|w| w.to_be_bytes()).collect::<Vec<u8>>();
            let mut entry = vec![0u8; 36];
            entry[..4].copy_from_slice(&36u32.to_be_bytes());
            entry[4..8].copy_from_slice(b"Hap1");
            entry[32..34].copy_from_slice(&self.width.to_be_bytes());
            entry[34..36].copy_from_slice(&self.height.to_be_bytes());
            let mut stsd = be(&[0, 1]);
            stsd.extend(entry);
            let mut stsz = be(&[0, self.stsz.0, self.stsz.1]);
            stsz.extend(be(&self.stsz.2));
            let mut stco = be(&[0, self.stco.0]);
            stco.extend(be(&self.stco.1));
            let stsc = be(&[0, 1, 1, self.stsz.2.len().max(1) as u32, 1]);
            let mut stts = be(&[0, self.stts.len() as u32]);
            for &(n, d) in &self.stts {
                stts.extend(be(&[n, d]));
            }
            let stbl: Vec<u8> = [
                mp4_box(b"stsd", &stsd),
                mp4_box(b"stsz", &stsz),
                mp4_box(b"stco", &stco),
                mp4_box(b"stsc", &stsc),
                mp4_box(b"stts", &stts),
            ]
            .concat();
            let mdhd = be(&[0, 0, 0, 2, 0, 0]);
            let mut hdlr = be(&[0, 0]);
            hdlr.extend_from_slice(b"vide");
            hdlr.extend([0u8; 12]);
            let mdia = [mp4_box(b"mdhd", &mdhd), mp4_box(b"hdlr", &hdlr), mp4_box(b"minf", &mp4_box(b"stbl", &stbl))].concat();
            let moov = mp4_box(b"moov", &mp4_box(b"trak", &mp4_box(b"mdia", &mdia)));
            [mp4_box(b"mdat", &self.mdat), moov].concat()
        }

        fn parse(&self) -> Result<ClipInfo> {
            parse_bytes(&self.bytes())
        }
    }

    /// Write an 8×8 HAP clip at 2 fps, one solid colour per frame (RGB565 DXT1),
    /// for tests that check what a playhead shows.
    pub(crate) fn write_solid_hap(path: &Path, colors: &[u16]) {
        let mut mdat = Vec::new();
        for &c in colors {
            mdat.extend([32, 0, 0, 0xAB]); // 32 bytes of uncompressed DXT1
            for _ in 0..4 {
                mdat.extend(c.to_le_bytes());
                mdat.extend(c.to_le_bytes());
                mdat.extend([0; 4]); // every texel colour 0
            }
        }
        let n = colors.len() as u32;
        let mov = Mov { stsz: (0, n, vec![36; n as usize]), stts: vec![(n, 1)], mdat, ..Mov::good() };
        std::fs::write(path, mov.bytes()).unwrap();
    }

    fn parse_bytes(bytes: &[u8]) -> Result<ClipInfo> {
        static N: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "wzrd-corrupt-{}-{}.mov",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        let info = read_clip_info(&mut File::open(&path).unwrap());
        let _ = std::fs::remove_file(&path);
        info
    }

    #[test]
    fn a_crafted_clip_parses() {
        let info = Mov::good().parse().unwrap();
        assert_eq!(info.samples.len(), 2);
        assert_eq!(info.samples[1], Sample { offset: 24, size: 16, start: 1 });
        assert_eq!(info.duration, 2);
    }

    /// Sample counts and table lengths come from the file: a lie is an error
    /// before anything is allocated for it (an allocation that big aborts the
    /// process, which no thread guard catches).
    #[test]
    fn a_table_that_claims_more_than_its_box_is_an_error() {
        let mov = Mov { stsz: (0, u32::MAX, vec![16, 16]), ..Mov::good() };
        assert!(format!("{:#}", mov.parse().unwrap_err()).contains("stsz"));
        let mov = Mov { stsz: (16, u32::MAX, vec![]), ..Mov::good() };
        assert!(format!("{:#}", mov.parse().unwrap_err()).contains("more than the file"));
        let mov = Mov { stco: (u32::MAX, vec![8]), ..Mov::good() };
        assert!(format!("{:#}", mov.parse().unwrap_err()).contains("stco"));
        let mov = Mov { width: 40000, ..Mov::good() };
        assert!(mov.parse().is_err());
    }

    /// A run of four billion frames in `stts` expands only the samples there
    /// are (it used to push one start per frame it claimed).
    #[test]
    fn a_huge_stts_run_expands_only_the_samples() {
        let info = Mov { stts: vec![(u32::MAX, 1)], ..Mov::good() }.parse().unwrap();
        assert_eq!(info.samples.len(), 2);
        assert_eq!(info.duration, u32::MAX as u64);
    }

    /// A half-written clip: the tables are there, the last frame's bytes
    /// aren't. Refused at open instead of reading past the end per frame.
    #[test]
    fn a_sample_past_the_end_of_the_file_is_an_error() {
        let len = Mov::good().bytes().len() as u32;
        // Point the chunk past the file.
        let mov = Mov { stco: (1, vec![len]), ..Mov::good() };
        assert!(format!("{:#}", mov.parse().unwrap_err()).contains("past the end"));
        // A sample far bigger than an 8×8 frame, inside a big enough file.
        let mov = Mov { stsz: (0, 2, vec![16, 4 << 20]), mdat: vec![0; (4 << 20) + 16], ..Mov::good() };
        assert!(format!("{:#}", mov.parse().unwrap_err()).contains("frame holds"));
        // A top-level box whose 64-bit size wraps the position (it used to
        // pass the bounds check, wrapped).
        let mut bytes = mp4_box(b"free", &[]);
        bytes.extend([0, 0, 0, 1]);
        bytes.extend(b"mdat");
        bytes.extend((u64::MAX - 4).to_be_bytes());
        bytes.extend([0u8; 16]);
        assert!(format!("{:#}", parse_bytes(&bytes).unwrap_err()).contains("malformed box"));
    }

    /// A HAP frame's snappy header names its decompressed size: one that
    /// claims more than the clip's frame holds is refused before `out` grows.
    #[test]
    fn a_frame_that_decompresses_too_big_is_an_error() {
        // Snappy varint 1 GiB, then nothing.
        let payload = [0x80, 0x80, 0x80, 0x80, 0x04];
        let mut frame = ((payload.len() as u32).to_le_bytes()[..3]).to_vec();
        frame.push(0xBB); // snappy, BC1
        frame.extend(payload);
        let mut out = Vec::new();
        let err = decode_hap(&frame, 4, &mut out).unwrap_err();
        assert!(format!("{err:#}").contains("holds 32"), "{err:#}");
        assert!(out.capacity() < 1 << 20);
        // Chunked: two raw 8-byte chunks against a 1-block (8-byte) BC1 frame.
        let section = |kind: u8, body: &[u8]| {
            let mut s = (body.len() as u32).to_le_bytes()[..3].to_vec();
            s.push(kind);
            s.extend_from_slice(body);
            s
        };
        let mut instructions = section(0x02, &[0x0A, 0x0A]);
        instructions.extend(section(0x03, &[8u32.to_le_bytes(), 8u32.to_le_bytes()].concat()));
        let mut payload = section(0x01, &instructions);
        payload.extend([0u8; 16]);
        assert!(decode_chunked(&payload, 8, &mut out).is_err());
        decode_chunked(&payload, 16, &mut out).unwrap();
    }

    #[test]
    fn non_hap_codec_is_refused_by_name() {
        let mut f = File::open(fixture("h264.mov")).unwrap();
        let info = read_clip_info(&mut f).unwrap();
        let err = BlockFormat::from_fourcc(&info.fourcc).unwrap_err();
        assert!(format!("{err}").contains("not HAP"), "{err}");
    }

    /// Fixtures (an ffmpeg ≥ 8.0 encoder: ≤ 7.x wrote another layout, `dxv.rs`):
    /// `ffmpeg -f lavfi -i testsrc2=size=<40x36|128x36>:rate=4:duration=2
    /// -c:v dxv -format dxt1 <dxv|dxv_fastpath>.mov` — 8 frames each.
    #[test]
    fn dxv_frames_decode_to_the_16_aligned_layout() {
        for (name, w, h, stored_w, stored_h) in [("dxv.mov", 40, 36, 12, 12), ("dxv_fastpath.mov", 128, 36, 32, 12)] {
            let mut f = File::open(fixture(name)).unwrap();
            let info = read_clip_info(&mut f).unwrap();
            assert_eq!(&info.fourcc, b"DXD3", "{name}");
            assert_eq!((info.width, info.height), (w, h), "{name}");
            assert_eq!(info.samples.len(), 8, "{name}");
            assert_eq!(BlockFormat::from_fourcc(&info.fourcc).unwrap(), BlockFormat::Bc1);
            let (mut raw, mut blocks) = (Vec::new(), Vec::new());
            for i in 0..info.samples.len() as u32 {
                assert_eq!(read_frame(&info, &f, i, &mut raw, &mut blocks).unwrap(), BlockFormat::Bc1, "{name}");
                assert_eq!(blocks.len(), stored_w * stored_h * 8, "{name}");
                assert!(blocks.iter().any(|&b| b != 0), "{name}: not vacuous");
            }
        }
    }

    fn dxv_info(width: u32, height: u32) -> ClipInfo {
        ClipInfo { fourcc: *DXV_FOURCC, width, height, timescale: 30, duration: 30, samples: Vec::new() }
    }

    /// The `write_slot` trap: 1080p has 3,840-byte rows (already at the copy
    /// pitch) but 272 stored rows against a 270-row slot, so a whole-frame copy
    /// would overrun it.
    #[test]
    fn staging_crops_a_dxv_and_leaves_a_hap_whole() {
        let hd = Layout::of(&dxv_info(1920, 1080), BlockFormat::Bc1).unwrap();
        assert_eq!((hd.width, hd.height, hd.row_bytes, hd.padded_row_bytes), (1920, 1080, 3840, 3840));
        assert_eq!((hd.source_row_bytes, hd.source_rows, hd.block_rows), (3840, 272, 270));
        let runs: Vec<_> = slot_copies(hd.source_bytes(), hd).collect();
        assert_eq!(runs.len(), 270);
        assert_eq!(runs[269], (269 * 3840, 3840, 269 * 3840));
        assert!(runs.iter().all(|r| r.0 + r.1 <= hd.slot_bytes() as usize));

        // Both axes unaligned: a stride wider than the row, a shown size
        // rounded up to 4.
        let odd = Layout::of(&dxv_info(1186, 666), BlockFormat::Bc1).unwrap();
        assert_eq!((odd.width, odd.height), (1188, 668));
        assert_eq!((odd.row_bytes, odd.padded_row_bytes), (2376, 2560));
        assert_eq!((odd.source_row_bytes, odd.source_rows, odd.block_rows), (2400, 168, 167));
        let runs: Vec<_> = slot_copies(odd.source_bytes(), odd).collect();
        assert_eq!(runs.len(), 167);
        assert_eq!(runs[1], (2560, 2376, 2400));
        assert!(runs.iter().all(|r| r.2 + r.1 <= odd.source_bytes()));

        // A HAP whose rows are at the pitch stays one copy, byte for byte.
        let hap = ClipInfo { fourcc: *b"Hap1", ..dxv_info(1920, 1080) };
        let l = Layout::of(&hap, BlockFormat::Bc1).unwrap();
        assert_eq!(slot_copies(l.source_bytes(), l).collect::<Vec<_>>(), [(0, l.source_bytes(), 0)]);
        // A HAP at another pitch: row by row, as before.
        let hap = ClipInfo { fourcc: *b"Hap1", ..dxv_info(64, 32) };
        let l = Layout::of(&hap, BlockFormat::Bc1).unwrap();
        assert_eq!((l.row_bytes, l.padded_row_bytes, l.block_rows), (128, 256, 8));
        assert_eq!(slot_copies(l.source_bytes(), l).nth(7), Some((7 * 256, 128, 7 * 128)));
        // Only DXV gets to round up.
        assert!(Layout::of(&ClipInfo { fourcc: *b"Hap1", ..dxv_info(202, 114) }, BlockFormat::Bc1).is_err());
    }

    /// Opens and decodes through the real path, both the padded-pitch and the
    /// `write_slot` fast-path shapes, and reports the texture's size.
    #[test]
    fn dxv_clips_open_at_the_rounded_up_size() {
        let Some(gpu) = crate::compositor::tests::test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        for (name, size) in [("dxv.mov", (40, 36)), ("dxv_fastpath.mov", (128, 36))] {
            let source = ImageSource::open(&gpu, &fixture(name), 1.25, ClipWindow::FULL).unwrap();
            assert_eq!(source.size(), size, "{name}");
            assert_eq!(source.encoding(), ImageEncoding::Rgba);
            let SourceKind::Clip { stream: c, .. } = &source.kind else { panic!("clip expected") };
            assert_eq!(c.current, Some(5), "{name}");
        }
    }

    /// A 4 s, 30 fps clip's sample table (no bytes behind it).
    fn four_seconds_at_30() -> ClipInfo {
        ClipInfo {
            fourcc: *b"Hap1",
            width: 4,
            height: 4,
            timescale: 30,
            duration: 30 * 4,
            samples: (0..120).map(|i| Sample { offset: 0, size: 0, start: i }).collect(),
        }
    }

    #[test]
    fn stateless_playhead_loops_and_reverses() {
        let info = four_seconds_at_30();
        assert_eq!(info.frame_at(0.0), 0);
        assert_eq!(info.frame_at(1.0), 30);
        assert_eq!(info.frame_at(3.999), 119);
        assert_eq!(info.frame_at(4.0), 0); // loops
        assert_eq!(info.frame_at(9.5), 45);
        assert_eq!(info.frame_at(-1.0 / 30.0), 119); // reverse wraps
    }

    #[test]
    fn a_window_trims_and_bounces_the_playhead() {
        let info = four_seconds_at_30();
        let d = info.duration_sec();
        // The whole clip is untouched, so its playhead stays stateless.
        assert_eq!(ClipWindow::FULL.map(9.5, d), 9.5);
        assert_eq!(ClipWindow::FULL.frames(&info), (0, 120));

        // Middle half, 1 s..3 s: wraps at 3 s, reverse wraps to the out point.
        let w = ClipWindow { start: 0.25, end: 0.75, bounce: false, seam: 0.0 };
        assert_eq!(w.frames(&info), (30, 90));
        assert_eq!(info.frame_at(w.map(0.0, d)), 30);
        assert_eq!(info.frame_at(w.map(1.0, d)), 60);
        assert_eq!(info.frame_at(w.map(2.0, d)), 30); // the seam
        assert_eq!(info.frame_at(w.map(-1.0 / 30.0, d)), 89);

        // Bounce turns at both ends and never leaves the window.
        let b = ClipWindow { bounce: true, ..w };
        assert_eq!(info.frame_at(b.map(1.0, d)), 60);
        assert_eq!(info.frame_at(b.map(3.0, d)), 60); // on the way back
        assert_eq!(info.frame_at(b.map(4.0, d)), 30); // back at the in point
        for i in 0..1000 {
            let f = info.frame_at(b.map(i as f64 * 0.01, d));
            assert!((30..90).contains(&f), "t={} frame {f}", i as f64 * 0.01);
        }

        // Seamless over the middle half with a 0.5 s fade: the playhead runs
        // 1.5 s..3 s, and over its last 0.5 s the start (1 s..1.5 s) fades in,
        // all of it by the wrap, exactly where the playhead lands: no jump.
        let s = ClipWindow { seam: 0.5, ..w };
        assert_eq!((s.frames(&info), s.head_frames(&info)), ((45, 90), (30, 46)));
        assert_eq!(s.map(0.0, d), 1.5);
        assert_eq!(s.seam_at(0.5, d, false), Some((1.0, 0.0))); // waits on the in point
        assert_eq!(s.seam_at(1.25, d, false), Some((1.25, 0.5)));
        let (head, mix) = s.seam_at(1.5 - 1e-9, d, false).unwrap();
        assert!((head - s.map(1.5, d)).abs() < 1e-6 && mix > 0.999, "{head} {mix}");
        // A seek lands on what it asked for, in the body or the head.
        assert!((s.map(s.raw_at(2.2, d), d) - 2.2).abs() < 1e-9);
        assert!((s.seam_at(s.raw_at(1.2, d), d, false).unwrap().0 - 1.2).abs() < 1e-9);
        // The fade is capped at half the window; bounce has no seam.
        assert_eq!(ClipWindow { seam: 9.0, ..w }.map(0.0, d), 2.0);
        assert_eq!(ClipWindow { bounce: true, ..s }.seam_at(1.25, d, false), None);

        // Bounce over the whole clip: the turn must not wrap to frame 0.
        let whole = ClipWindow { start: 0.0, end: 1.0, bounce: true, seam: 0.0 };
        assert_eq!(info.frame_at(whole.map(4.0, d)), 119);
    }

    /// The window's seam is a loop seam: not stale, so a trimmed loop never
    /// blinks unbound for the frames the decoder needs to land on the in point.
    #[test]
    fn a_window_seam_does_not_read_as_stale() {
        let info = four_seconds_at_30();
        let (lo, hi) = ClipWindow { start: 0.25, end: 0.75, bounce: false, seam: 0.0 }.frames(&info);
        assert!(near_playhead(89, 30, hi - lo, 0.5));
        assert!(!near_playhead(89, 30, 120, 0.5), "against the whole clip it would blink every loop");
        assert!(!near_playhead(60, 30, hi - lo, 0.5)); // a real gap still does
    }

    #[test]
    fn near_playhead_tolerates_lag_but_not_an_idle_gap() {
        // 1× at 60 Hz on a 30 fps, 300-frame clip: half a frame per tick.
        assert!(near_playhead(100, 100, 300, 0.5));
        assert!(near_playhead(97, 100, 300, 0.5)); // decoder a few behind
        assert!(near_playhead(298, 1, 300, 0.5)); // across the loop seam
        assert!(near_playhead(101, 100, 300, 0.5)); // reversed rate
        assert!(!near_playhead(40, 100, 300, 0.5)); // woke after 2 s idle
        // 8×: four frames of playhead per tick widen the window to 16.
        assert!(near_playhead(86, 100, 300, 4.0));
        assert!(!near_playhead(60, 100, 300, 4.0));
    }

    /// A clip opens with the playhead frame already uploaded — never
    /// black, never frame 0 first.
    #[test]
    fn open_starts_on_the_playhead_frame() {
        let Some(gpu) = crate::compositor::tests::test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let source = ImageSource::open(&gpu, &fixture("hap.mov"), 1.25, ClipWindow::FULL).unwrap();
        let SourceKind::Clip { stream: c, .. } = &source.kind else { panic!("clip expected") };
        assert_eq!(c.current, Some(5)); // 4 fps: 1.25 s → frame 5
        assert!(source.is_current(1.25, 0.0, ClipWindow::FULL));
    }

    /// A design leg paced to its 30 Hz preview renders every other 60 Hz
    /// frame and is fed in between: each render still shows the playhead's
    /// own frame (the ring never starves holding a fed frame back), with a
    /// clip advancing more than a frame per tick.
    #[test]
    fn a_fed_stream_renders_every_other_frame_without_stale_frames() {
        let Some(gpu) = crate::compositor::tests::test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        // 16 fps × rate 4 = 64 clip frames/s against 60 Hz ticks.
        let mut source = ImageSource::open(&gpu, &fixture("hap_long.mov"), 0.0, ClipWindow::FULL).unwrap();
        let (mut stale, mut renders) = (0, 0);
        for tick in 0..120u32 {
            let playhead = tick as f64 / 60.0 * 4.0;
            if tick % 2 == 0 {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                source.encode_upload(&mut encoder, playhead, ClipWindow::FULL);
                gpu.queue.submit(std::iter::once(encoder.finish()));
                let SourceKind::Clip { stream: c, .. } = &source.kind else { panic!("clip expected") };
                if tick >= 10 {
                    renders += 1;
                    stale += usize::from(c.current != Some(c.info.frame_at(playhead)));
                }
            } else {
                source.feed(playhead, ClipWindow::FULL);
            }
            source.after_submit();
            let _ = gpu.device.poll(wgpu::PollType::Poll);
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
        assert!(stale <= 2, "{stale} of {renders} renders showed a stale frame");
    }

    /// Dropping a source ends its decode thread (studio P1 gate: closing
    /// the Studio monitor releases it). The thread holds the only other
    /// strong ref to the stream's stats, so it is gone once that is.
    #[test]
    fn dropping_a_clip_ends_its_decode_thread() {
        let Some(gpu) = crate::compositor::tests::test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let source = ImageSource::open(&gpu, &fixture("hap.mov"), 0.0, ClipWindow::FULL).unwrap();
        let SourceKind::Clip { stream: c, .. } = &source.kind else { panic!("clip expected") };
        let weak = Arc::downgrade(&c.stats);
        assert!(weak.strong_count() >= 2, "decode thread holds a ref");
        drop(source);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while weak.strong_count() > 0 {
            assert!(std::time::Instant::now() < deadline, "decode thread still alive");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// `open_many` = `open` per job, results in job order, failures per job.
    #[test]
    fn open_many_keeps_job_order() {
        let Some(gpu) = crate::compositor::tests::test_gpu() else {
            eprintln!("no BC-capable adapter — skipping");
            return;
        };
        let jobs = [
            (fixture("hap.mov"), 1.25),
            (fixture("missing.mov"), 0.0),
            (fixture("hap_q.mov"), 0.5),
        ];
        let jobs: Vec<_> = jobs.into_iter().map(|(p, t)| (p, t, ClipWindow::FULL)).collect();
        let out = ImageSource::open_many(&gpu, &jobs);
        assert_eq!(out.len(), 3);
        let frame = |r: &Result<ImageSource>| match &r.as_ref().unwrap().kind {
            SourceKind::Clip { stream: c, .. } => c.current,
            _ => panic!("clip expected"),
        };
        assert_eq!(frame(&out[0]), Some(5));
        assert!(format!("{:#}", out[1].as_ref().err().unwrap()).contains("missing.mov"));
        assert_eq!(frame(&out[2]), Some(2));
        assert_eq!(out[2].as_ref().unwrap().encoding(), ImageEncoding::YCoCg);
    }

    #[test]
    fn prefetch_step_ignores_one_outlier() {
        let step = |v: &[f64]| {
            let mut ring = [0.0; STEP_HISTORY];
            for (i, x) in v.iter().enumerate() {
                ring[i % STEP_HISTORY] = *x;
            }
            prefetch_step(&ring, v.len())
        };
        assert_eq!(step(&[]), 1);
        assert_eq!(step(&[0.5, 0.5, 0.5, 0.5]), 1); // 30 fps clip at 60 Hz
        assert_eq!(step(&[0.5, 0.5, 2.0]), 1); // one hitch
        assert_eq!(step(&[0.5, 0.5, 60.0, 0.5]), 1); // woke from idle
        assert_eq!(step(&[0.5, 4.0, 4.0]), 4); // real 8× change, two frames in
        assert_eq!(step(&[-0.5, -0.5, -0.5]), -1); // reverse
        assert_eq!(step(&[0.5, -2.0, -2.0]), -2);
        assert_eq!(step(&[1.0, 1.5, 1.5]), 1); // 30 fps clip at a 24 Hz render rate
        assert_eq!(step(&[1.65, 1.65, 1.0]), 1);
    }

    #[test]
    fn ahead_is_directional_and_modular() {
        assert_eq!(ahead(5, 7, 1, 10), 2);
        assert_eq!(ahead(7, 5, 1, 10), 8);
        assert_eq!(ahead(7, 5, -1, 10), 2);
        assert_eq!(ahead(9, 1, 1, 10), 2);
        assert_eq!(ahead(3, 3, 1, 10), 0);
    }
}
