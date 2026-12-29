//! The LED link (render-engine.md "LED link"): every frame, measure the live
//! picture and send about 50 numbers over UDP to one `host:port`, so an LED
//! rig in the room can take its colours and its flashes from the wall.
//!
//! Wire contract **C-LED v2**, two OSC messages, each its own datagram:
//!
//! ```text
//! /wzrd/colors   50 floats: level, white, then 12 x (r, g, b, weight)
//! /wzrd/masters  2 floats:  the live leg's master brightness, saturation
//! ```
//!
//! The picture is sampled after the TAKE crossfade and before the masters and
//! everything projector-specific. No pixels leave the engine, and the engine
//! never learns what receives the numbers.
//!
//! Everything lives here: the link state ([`LedLink`]), the pure extractor
//! ([`extract`]), the sender thread (`led-out`) and the resolver thread
//! (`led-resolve`). Link off costs nothing: both threads sit blocked.

use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, RecvTimeoutError, Sender, TrySendError};
use serde::{Deserialize, Serialize};

/// The port a target without one means.
pub const DEFAULT_PORT: u16 = 9100;
/// The sampled picture: 32 x 18 linear RGB pixels.
pub const GRID_W: u32 = 32;
pub const GRID_H: u32 = 18;
pub const PIXELS: usize = (GRID_W * GRID_H) as usize;
/// The tap's first target, 8 x the grid: enough fragments to spread the
/// composite's reads over the GPU's tiles (`fs_led` hardcodes this size).
const MID_W: u32 = GRID_W * 8;
const MID_H: u32 = GRID_H * 8;
/// One readback: `Rgba16Float`, 8 bytes a pixel, rows already 256-aligned.
pub const READBACK_BYTES: usize = PIXELS * 8;
/// Hue bins in `/wzrd/colors`.
pub const BINS: usize = 12;
/// `level`, `white`, then `BINS x (r, g, b, weight)`.
pub const COLOR_ARGS: usize = 2 + BINS * 4;
pub const COLORS_ADDR: &str = "/wzrd/colors";
pub const MASTERS_ADDR: &str = "/wzrd/masters";
/// Below this mean coloured light per pixel every weight is 0: compression
/// noise in a black clip must not be normalised into full-weight colours.
const MIN_COLOUR: f32 = 0.001;
/// The resolver looks the target up again this often while the link is on
/// (the receiver may join the network, or change address, after WZRD starts).
const RESOLVE_EVERY: Duration = Duration::from_secs(5);

/// `led.get` / `led.set`'s reply, and what the shell persists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedSetting {
    pub enabled: bool,
    /// `host` or `host:port`; empty = none yet.
    pub target: String,
}

/// One captured frame on its way to the sender: the tap's raw readback plus
/// the live masters read at capture.
pub struct Job {
    pub pixels: [u8; READBACK_BYTES],
    pub brightness: f32,
    pub saturation: f32,
}

/// What both threads share with the link; they never hold the [`LedLink`]
/// itself, so dropping it closes their channels and they exit.
struct Shared {
    enabled: AtomicBool,
    target: Mutex<String>,
    addr: Mutex<Option<SocketAddr>>,
    /// The GPU tap hit an error and switched itself off until the next `set`.
    tap_failed: AtomicBool,
    /// `/wzrd/colors` datagrams that left.
    sent: AtomicU64,
    send_errors: AtomicU64,
    /// Captured frames the busy sender never took.
    dropped: AtomicU64,
}

struct Threads {
    jobs: Sender<Job>,
    wake_resolver: Sender<()>,
}

/// The link's state: one `Arc` shared by `Core` and the RPC context.
pub struct LedLink {
    shared: Arc<Shared>,
    /// Started on the first enable.
    threads: Mutex<Option<Threads>>,
    /// The counters at the last [`LedLink::cell`], for its per-second rates.
    sampled: Mutex<(Instant, u64, u64)>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl LedLink {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            shared: Arc::new(Shared {
                enabled: AtomicBool::new(false),
                target: Mutex::new(String::new()),
                addr: Mutex::new(None),
                tap_failed: AtomicBool::new(false),
                sent: AtomicU64::new(0),
                send_errors: AtomicU64::new(0),
                dropped: AtomicU64::new(0),
            }),
            threads: Mutex::new(None),
            sampled: Mutex::new((Instant::now(), 0, 0)),
        })
    }

    /// The per-frame check: one atomic load.
    pub fn enabled(&self) -> bool {
        self.shared.enabled.load(Ordering::Relaxed)
    }

    pub fn get(&self) -> LedSetting {
        LedSetting { enabled: self.enabled(), target: lock(&self.shared.target).clone() }
    }

    /// `led.set`: either field may be left as it is. A target that doesn't
    /// parse is refused and nothing changes. Every call re-arms a failed tap.
    pub fn set(&self, enabled: Option<bool>, target: Option<&str>) -> Result<LedSetting, String> {
        if let Some(target) = target {
            let target = target.trim();
            parse_target(target)?;
            let mut current = lock(&self.shared.target);
            if *current != target {
                *current = target.to_string();
                // Never keep sending to the host the operator just replaced.
                *lock(&self.shared.addr) = None;
            }
        }
        if let Some(on) = enabled {
            self.shared.enabled.store(on, Ordering::Relaxed);
        }
        self.shared.tap_failed.store(false, Ordering::Relaxed);
        if self.enabled() {
            let mut threads = lock(&self.threads);
            let threads = threads.get_or_insert_with(|| spawn_threads(&self.shared));
            let _ = threads.wake_resolver.try_send(());
        }
        Ok(self.get())
    }

    /// Hand a captured frame to the sender. A busy sender drops it (counted):
    /// the next frame is 17 ms away and nothing here may wait.
    pub fn submit(&self, job: Job) {
        if !self.enabled() {
            return; // the tap also runs for the `light` channel alone
        }
        let threads = lock(&self.threads);
        let Some(threads) = threads.as_ref() else { return };
        if let Err(TrySendError::Full(_)) = threads.jobs.try_send(job) {
            self.shared.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The GPU tap failed: it stays off until the next `set`, and the cell reads `down`.
    pub fn fail_tap(&self) {
        self.shared.tap_failed.store(true, Ordering::Relaxed);
    }

    pub fn tap_failed(&self) -> bool {
        self.shared.tap_failed.load(Ordering::Relaxed)
    }

    /// The `connectivity` cell: `(status, detail)`. `off`, `ok` (packets
    /// leaving), `warn` (host not resolved, send errors, nothing captured) or
    /// `down` (the tap failed). Rates cover the time since the last call.
    pub fn cell(&self) -> (&'static str, Option<String>) {
        let s = &self.shared;
        let (sent, errors) = (s.sent.load(Ordering::Relaxed), s.send_errors.load(Ordering::Relaxed));
        let (rate, new_errors) = {
            let mut sampled = lock(&self.sampled);
            let secs = sampled.0.elapsed().as_secs_f64().max(1e-3);
            let out = ((sent - sampled.1) as f64 / secs, errors - sampled.2);
            *sampled = (Instant::now(), sent, errors);
            out
        };
        if !self.enabled() {
            return ("off", None);
        }
        if self.tap_failed() {
            return ("down", Some("the colour tap hit a GPU error; switch the link off and on".into()));
        }
        let target = lock(&s.target).clone();
        if target.is_empty() {
            return ("warn", Some("no target set".into()));
        }
        let Some(addr) = *lock(&s.addr) else {
            return ("warn", Some(format!("{target}: host not resolved")));
        };
        if new_errors > 0 {
            return ("warn", Some(format!("{addr}: {new_errors} send errors")));
        }
        let detail = Some(format!("{addr} · {rate:.0} packets/s"));
        (if rate > 0.0 { "ok" } else { "warn" }, detail)
    }
}

/// Never two captures closer than this (the contract's rate rule). 10 ms
/// never skips a frame of a 60 Hz output, whose frame hook jitters between
/// 13 and 20 ms, and holds a 120 Hz output to every other frame.
const MIN_CAPTURE_GAP: Duration = Duration::from_millis(10);
/// Readback buffers: one is normally in flight, three ride out a slow map.
const POOL: usize = 3;
const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_ERR: u8 = 2;

/// One readback in flight: its map state and the masters read at capture.
struct Flight {
    map: Arc<AtomicU8>,
    brightness: f32,
    saturation: f32,
    seq: u64,
}

/// The tap's second step: the exact mean of each 8 x 8 block of the first
/// target. 4 x 4 bilinear taps, each on the corner four texels share.
const REDUCE_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cell = vec2<f32>(8.0) / vec2<f32>(textureDimensions(src));
    let lo = in.uv - cell * 0.5;
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let at = lo + (vec2<f32>(f32(x), f32(y)) + 0.5) * 0.25 * cell;
            sum += textureSampleLevel(src, src_sampler, at, 0.0).rgb;
        }
    }
    return vec4<f32>(sum / 16.0, 1.0);
}
"#;

/// The GPU side of the link, owned by `Core` and built on the first frame
/// the link is on. Two passes in one encoder: `fs_led` (final_pass.wgsl)
/// box-averages the live composite (mixed with the design composite during a
/// TAKE) into a 256 x 144 target, then [`REDUCE_WGSL`] averages that into the
/// 32 x 18 `Rgba16Float` grid, which is copied to a pooled buffer and mapped
/// without ever waiting. The first pass binds the final pass's own bind
/// group, so it follows a resize for free and reads the crossfade mix from
/// the same uniform as the projector.
pub struct LedTap {
    pipeline: wgpu::RenderPipeline,
    mid_view: wgpu::TextureView,
    reduce: wgpu::RenderPipeline,
    reduce_bind_group: wgpu::BindGroup,
    target: wgpu::Texture,
    view: wgpu::TextureView,
    pool: [(wgpu::Buffer, Option<Flight>); POOL],
    last_capture: Option<Instant>,
    seq: u64,
}

impl LedTap {
    pub fn new(gpu: &crate::gpu::GpuContext) -> Self {
        use wgpu::TextureUsages as Usage;
        let format = wgpu::TextureFormat::Rgba16Float;
        let texture = |label: &str, width: u32, height: u32, usage: Usage| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let mid = texture("led tap mid", MID_W, MID_H, Usage::RENDER_ATTACHMENT | Usage::TEXTURE_BINDING);
        let mid_view = mid.create_view(&wgpu::TextureViewDescriptor::default());
        let target = texture("led tap target", GRID_W, GRID_H, Usage::RENDER_ATTACHMENT | Usage::COPY_SRC);
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("led reduce bind group layout"),
            entries: &[
                crate::gpu::texture_entry(0, wgpu::TextureViewDimension::D2, true),
                crate::gpu::sampler_entry(1),
            ],
        });
        let reduce_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("led reduce bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&mid_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&gpu.composite_sampler) },
            ],
        });
        let reduce = crate::gpu::output_pipeline(
            &gpu.device,
            "led reduce",
            crate::gpu::compose_output_shader(REDUCE_WGSL),
            &[Some(&layout)],
            "fs_main",
            format,
        );
        let pool = std::array::from_fn(|_| {
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("led tap readback"),
                size: READBACK_BYTES as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            (buffer, None)
        });
        Self {
            pipeline: gpu.create_led_pipeline(),
            mid_view,
            reduce,
            reduce_bind_group,
            target,
            view,
            pool,
            last_capture: None,
            seq: 0,
        }
    }

    /// One frame of the link, after the frame's own submit: hand finished
    /// readbacks to the sender, then capture this frame if 10 ms have passed
    /// and a buffer is free. Never waits on the GPU. `timestamps` is asked
    /// only when a capture is encoded.
    pub fn frame<'t>(
        &mut self,
        gpu: &crate::gpu::GpuContext,
        link: &LedLink,
        (brightness, saturation): (f32, f32),
        timestamps: impl FnOnce() -> Option<wgpu::RenderPassTimestampWrites<'t>>,
        mut light: impl FnMut(f32),
    ) {
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        // Oldest first, so a sender that is free takes them in order.
        let mut done: Vec<usize> = (0..POOL)
            .filter(|i| self.pool[*i].1.as_ref().is_some_and(|f| f.map.load(Ordering::Acquire) != MAP_PENDING))
            .collect();
        done.sort_by_key(|i| self.pool[*i].1.as_ref().map(|f| f.seq));
        for i in done {
            let (buffer, flight) = &mut self.pool[i];
            let flight = flight.take().expect("filtered above");
            if flight.map.load(Ordering::Acquire) == MAP_OK {
                if let Ok(data) = buffer.slice(..).get_mapped_range() {
                    let mut pixels = [0u8; READBACK_BYTES];
                    pixels.copy_from_slice(&data);
                    light(light_level(&pixels) * flight.brightness);
                    link.submit(Job { pixels, brightness: flight.brightness, saturation: flight.saturation });
                }
            }
            buffer.unmap();
        }

        let now = Instant::now();
        if self.last_capture.is_some_and(|t| now.duration_since(t) < MIN_CAPTURE_GAP) {
            return;
        }
        let Some((buffer, flight)) = self.pool.iter_mut().find(|(_, f)| f.is_none()) else {
            link.shared.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        self.last_capture = Some(now);
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("led tap") });
        {
            // The timed pass: it does the composite's reads, the second is 9,216 taps.
            let mut pass = crate::gpu::clear_pass(&mut encoder, "led tap", &self.mid_view, wgpu::Color::BLACK, timestamps());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &gpu.final_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = crate::gpu::clear_pass(&mut encoder, "led reduce", &self.view, wgpu::Color::BLACK, None);
            pass.set_pipeline(&self.reduce);
            pass.set_bind_group(0, &self.reduce_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(GRID_W * 8), rows_per_image: None },
            },
            wgpu::Extent3d { width: GRID_W, height: GRID_H, depth_or_array_layers: 1 },
        );
        gpu.queue.submit(std::iter::once(encoder.finish()));
        let map = Arc::new(AtomicU8::new(MAP_PENDING));
        let cb = Arc::clone(&map);
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            cb.store(if res.is_ok() { MAP_OK } else { MAP_ERR }, Ordering::Release);
        });
        self.seq += 1;
        *flight = Some(Flight { map, brightness, saturation, seq: self.seq });
    }
}

/// `host` or `host:port` → the host and port to look up; `None` for an empty
/// target. Hostnames and IPv4 literals only (the sender's socket is IPv4).
fn parse_target(target: &str) -> Result<Option<(String, u16)>, String> {
    let target = target.trim();
    if target.is_empty() {
        return Ok(None);
    }
    let (host, port) = match target.rsplit_once(':') {
        Some((host, port)) => {
            let port = port.parse::<u16>().ok().filter(|p| *p != 0);
            (host, port.ok_or_else(|| format!("led target {target:?}: the port must be 1..65535"))?)
        }
        None => (target, DEFAULT_PORT),
    };
    if host.is_empty() || host.contains(|c: char| c.is_whitespace() || c == ':' || c == '/') {
        return Err(format!("led target {target:?}: expected host or host:port"));
    }
    Ok(Some((host.to_string(), port)))
}

/// The first IPv4 address of `target`. An mDNS name often resolves to IPv6
/// first, which the sender's socket cannot reach and the receiver doesn't
/// listen on. Blocks for seconds on an absent `.local` name.
fn resolve(target: &str) -> Option<SocketAddr> {
    let (host, port) = parse_target(target).ok()??;
    (host.as_str(), port).to_socket_addrs().ok()?.find(SocketAddr::is_ipv4)
}

fn spawn_threads(shared: &Arc<Shared>) -> Threads {
    let (jobs, job_rx) = bounded::<Job>(1);
    let (wake_resolver, wake_rx) = bounded::<()>(1);
    let spawn = |name: &str, body: Box<dyn FnOnce() + Send>| {
        if let Err(e) = std::thread::Builder::new().name(name.into()).spawn(body) {
            log::error!("led link: starting thread {name}: {e}");
        }
    };
    let (s, wake) = (Arc::clone(shared), wake_resolver.clone());
    spawn("led-out", Box::new(move || sender_thread(&s, job_rx, wake)));
    let s = Arc::clone(shared);
    spawn("led-resolve", Box::new(move || resolver_thread(&s, wake_rx)));
    Threads { jobs, wake_resolver }
}

/// `led-out`: blocked on the channel; per job, extract, encode, send. It
/// never resolves a name.
fn sender_thread(shared: &Shared, jobs: Receiver<Job>, wake_resolver: Sender<()>) {
    let mut socket: Option<UdpSocket> = None;
    for job in jobs {
        let Some(addr) = *lock(&shared.addr) else { continue };
        if socket.is_none() {
            socket = UdpSocket::bind("0.0.0.0:0").map_err(|e| log::warn!("led link: binding the UDP socket: {e}")).ok();
        }
        let Some(sock) = socket.as_ref() else {
            shared.send_errors.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let colors = extract(&decode_pixels(&job.pixels));
        let sent = sock
            .send_to(&encode(COLORS_ADDR, &colors), addr)
            .and_then(|_| sock.send_to(&encode(MASTERS_ADDR, &[job.brightness, job.saturation]), addr));
        match sent {
            Ok(_) => {
                shared.sent.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                // The route or the address may have changed: look it up again.
                shared.send_errors.fetch_add(1, Ordering::Relaxed);
                let _ = wake_resolver.try_send(());
            }
        }
    }
}

/// `led-resolve`: owns the address. Resolves on a change, every
/// [`RESOLVE_EVERY`] while the link is on, and after a send error; blocked
/// while the link is off.
fn resolver_thread(shared: &Shared, wake: Receiver<()>) {
    loop {
        let woken = if shared.enabled.load(Ordering::Relaxed) {
            wake.recv_timeout(RESOLVE_EVERY)
        } else {
            wake.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        if woken == Err(RecvTimeoutError::Disconnected) {
            return;
        }
        if !shared.enabled.load(Ordering::Relaxed) {
            continue;
        }
        let target = lock(&shared.target).clone();
        let addr = resolve(&target);
        // A target replaced during the lookup has its own wake pending.
        if *lock(&shared.target) == target {
            *lock(&shared.addr) = addr;
        }
    }
}

fn encode(addr: &str, values: &[f32]) -> Vec<u8> {
    let args = values.iter().map(|v| rosc::OscType::Float(*v)).collect();
    rosc::encoder::encode(&rosc::OscPacket::Message(rosc::OscMessage { addr: addr.into(), args }))
        .expect("encodable OSC message")
}

/// The tap's `Rgba16Float` readback → linear RGB.
fn decode_pixels(bytes: &[u8; READBACK_BYTES]) -> Vec<[f32; 3]> {
    let channel = |px: &[u8], c: usize| half::f16::from_le_bytes([px[c * 2], px[c * 2 + 1]]).to_f32();
    bytes.chunks_exact(8).map(|px| [channel(px, 0), channel(px, 1), channel(px, 2)]).collect()
}

/// The mean over the picture of each pixel's strongest channel, linear, 0..1 (the contract's `level`).
fn light_level(bytes: &[u8; READBACK_BYTES]) -> f32 {
    let sum: f32 = decode_pixels(bytes).iter().map(|px| px.iter().fold(0.0f32, |a, v| a.max(v.min(1.0)))).sum();
    sum / PIXELS as f32
}

/// The standard piecewise sRGB encode.
fn srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Bin `i`'s centre: the pure linear colour at hue `i / 12`, sRGB-encoded.
fn centre_colour(i: usize) -> [f32; 3] {
    let h = i as f32 * 6.0 / BINS as f32;
    let x = 1.0 - (h % 2.0 - 1.0).abs();
    let rgb = match h as u32 {
        0 => [1.0, x, 0.0],
        1 => [x, 1.0, 0.0],
        2 => [0.0, 1.0, x],
        3 => [0.0, x, 1.0],
        4 => [x, 0.0, 1.0],
        _ => [1.0, 0.0, x],
    };
    rgb.map(srgb)
}

/// Linear RGB pixels → `/wzrd/colors`' 50 floats (the contract's maths, in
/// linear light, nothing smoothed). Fixed hue bins with a linear split
/// between neighbours, so every output is a continuous function of the
/// pixels; the one deliberate jump is the [`MIN_COLOUR`] rule.
pub fn extract(pixels: &[[f32; 3]]) -> [f32; COLOR_ARGS] {
    let mut out = [0.0f32; COLOR_ARGS];
    let (mut white_sum, mut level_sum) = (0.0f32, 0.0f32);
    let mut amount = [0.0f32; BINS];
    let mut vec = [[0.0f32; 3]; BINS];
    for px in pixels {
        // `max` first: a NaN from the GPU reads as 0.
        let [r, g, b] = px.map(|v| v.max(0.0).min(1.0));
        let min = r.min(g).min(b);
        white_sum += min;
        level_sum += r.max(g).max(b);
        let c = [r - min, g - min, b - min];
        let chroma = c[0].max(c[1]).max(c[2]);
        if chroma <= 0.0 {
            continue;
        }
        // The hexagon hue, in sixths of a turn (0..6).
        let h6 = if c[0] >= chroma {
            ((c[1] - c[2]) / chroma).rem_euclid(6.0)
        } else if c[1] >= chroma {
            (c[2] - c[0]) / chroma + 2.0
        } else {
            (c[0] - c[1]) / chroma + 4.0
        };
        let p = h6 * (BINS as f32 / 6.0);
        let i = (p.floor() as usize) % BINS;
        let j = (i + 1) % BINS;
        let t = p.fract();
        for (bin, share) in [(i, 1.0 - t), (j, t)] {
            amount[bin] += share * chroma;
            for k in 0..3 {
                vec[bin][k] += share * c[k];
            }
        }
    }
    let n = pixels.len().max(1) as f32;
    let total: f32 = amount.iter().sum();
    out[0] = level_sum / n;
    out[1] = if white_sum + total > 0.0 { white_sum / (white_sum + total) } else { 0.0 };
    let coloured = total / n >= MIN_COLOUR;
    for i in 0..BINS {
        let peak = vec[i][0].max(vec[i][1]).max(vec[i][2]);
        let (rgb, weight) = if coloured && amount[i] > 0.0 && peak > 0.0 {
            (vec[i].map(|v| srgb(v / peak)), amount[i] / total)
        } else {
            (centre_colour(i), 0.0)
        };
        out[2 + i * 4..][..3].copy_from_slice(&rgb);
        out[2 + i * 4 + 3] = weight;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bin(out: &[f32; COLOR_ARGS], i: usize) -> [f32; 4] {
        out[2 + i * 4..][..4].try_into().unwrap()
    }

    fn close(got: &[f32], want: &[f32]) -> bool {
        got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 0.001)
    }

    /// The contract's five test vectors (shared with the receiver's repo).
    #[test]
    fn extractor_matches_the_contract_vectors() {
        let all = |c: [f32; 3]| vec![c; PIXELS];
        // (picture, level, white, bins with weight)
        let mut halves = all([1.0, 0.0, 0.0]);
        halves[PIXELS / 2..].fill([0.0, 0.0, 1.0]);
        let cases: Vec<(Vec<[f32; 3]>, f32, f32, Vec<(usize, [f32; 4])>)> = vec![
            (halves, 1.0, 0.0, vec![(0, [1.0, 0.0, 0.0, 0.5]), (8, [0.0, 0.0, 1.0, 0.5])]),
            (all([1.0, 0.5, 0.5]), 1.0, 0.5, vec![(0, [1.0, 0.0, 0.0, 1.0])]),
            (all([1.0, 0.5, 0.0]), 1.0, 0.0, vec![(1, [1.0, 0.735, 0.0, 1.0])]),
            (all([1.0, 0.25, 0.0]), 1.0, 0.0, vec![(0, [1.0, 0.537, 0.0, 0.5]), (1, [1.0, 0.537, 0.0, 0.5])]),
            (all([0.0, 0.0, 0.0]), 0.0, 0.0, vec![]),
        ];
        for (n, (picture, level, white, bins)) in cases.iter().enumerate() {
            let out = extract(picture);
            assert!(close(&out[..2], &[*level, *white]), "vector {n}: level/white {:?}", &out[..2]);
            let mut weight_sum = 0.0;
            for i in 0..BINS {
                let got = bin(&out, i);
                weight_sum += got[3];
                match bins.iter().find(|(b, _)| *b == i) {
                    Some((_, want)) => assert!(close(&got, want), "vector {n}: bin {i} = {got:?}, want {want:?}"),
                    // Every other bin is empty and sends its centre colour, never black.
                    None => {
                        assert!(got[3].abs() <= 0.001, "vector {n}: bin {i} weight {}", got[3]);
                        assert!(close(&got[..3], &centre_colour(i)), "vector {n}: bin {i} colour {got:?}");
                        assert!(got[..3].iter().any(|v| *v > 0.99), "vector {n}: bin {i} is dark");
                    }
                }
            }
            let want_sum = if bins.is_empty() { 0.0 } else { 1.0 };
            assert!((weight_sum - want_sum).abs() <= 0.001, "vector {n}: weights sum to {weight_sum}");
        }
        assert!(close(&centre_colour(1), &[1.0, 0.735, 0.0]));
    }

    /// One job through the real sender thread to a local socket: both
    /// messages arrive at the contract's addresses with its argument counts.
    /// This is what catches a silent format break against the receiver.
    #[test]
    fn worker_sends_both_contract_messages() {
        let listener = UdpSocket::bind("127.0.0.1:0").unwrap();
        listener.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let link = LedLink::new();
        assert!(link.set(Some(true), Some("127.0.0.1:notaport")).is_err());
        assert!(!link.enabled(), "a refused target changes nothing");
        link.set(Some(true), Some(&format!("127.0.0.1:{}", listener.local_addr().unwrap().port()))).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while lock(&link.shared.addr).is_none() {
            assert!(Instant::now() < deadline, "the target never resolved");
            std::thread::sleep(Duration::from_millis(5));
        }
        // All pixels linear (1, 0.5, 0.5) as half floats.
        let mut pixels = [0u8; READBACK_BYTES];
        for px in pixels.chunks_exact_mut(8) {
            for (c, v) in [1.0f32, 0.5, 0.5, 1.0].iter().enumerate() {
                px[c * 2..][..2].copy_from_slice(&half::f16::from_f32(*v).to_le_bytes());
            }
        }
        link.submit(Job { pixels, brightness: 0.25, saturation: 1.5 });

        let mut seen = std::collections::HashMap::new();
        let mut buf = [0u8; 2048];
        for _ in 0..2 {
            let (n, _) = listener.recv_from(&mut buf).expect("a datagram per message");
            let (_, packet) = rosc::decoder::decode_udp(&buf[..n]).unwrap();
            let rosc::OscPacket::Message(msg) = packet else { panic!("a bundle, not a message") };
            let floats: Vec<f32> = msg
                .args
                .iter()
                .map(|a| match a {
                    rosc::OscType::Float(v) => *v,
                    other => panic!("{}: non-float argument {other:?}", msg.addr),
                })
                .collect();
            seen.insert(msg.addr, floats);
        }
        let colors = &seen["/wzrd/colors"];
        assert_eq!(colors.len(), 50);
        assert!(close(&colors[..6], &[1.0, 0.5, 1.0, 0.0, 0.0, 1.0]), "{:?}", &colors[..6]);
        assert_eq!(seen["/wzrd/masters"], vec![0.25, 1.5]);
        // The sender counts the frame after its second `send_to` returns.
        while link.shared.sent.load(Ordering::Relaxed) == 0 {
            assert!(Instant::now() < deadline, "the sent counter never moved");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(link.cell().0, "ok");
        assert_eq!(parse_target("ledpi.local").unwrap(), Some(("ledpi.local".into(), DEFAULT_PORT)));
    }
}
