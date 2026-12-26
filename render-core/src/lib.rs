//! WZRD `render-core` — realtime additive projection-mapping engine.
//!
//! Phases 0–3 shipped the standalone playable engine. Phase 4 wraps the same
//! engine in a Tauri shell that drives it as a subprocess over a localhost
//! JSON-RPC WebSocket — the same RPC surface Phase 7 needs for MCP. The
//! crate exposes a small public API (`Cli` + `run`) so both the bundled
//! `render-core` binary *and* the Tauri sidecar use the same entry point.
//!
//! Headless agent loop is unchanged: invoke `run(Cli { scene, … })` with no
//! `ws_addr` and the engine ignores its IPC surface entirely.
//!
//! Engine logic is split host-agnostically (app-collapse Step 1): `core::Core`
//! owns GPU/plan/drivers/telemetry/WS and takes any `wgpu::SurfaceTarget`;
//! `app::WinitHost` is the standalone binary's winit event-loop wrapper. An
//! embedder (e.g. a future in-process Tauri host) constructs `Core` directly
//! and drives it from its own render thread.

pub mod alignment;
pub mod app;
pub mod bench;
pub mod clip_envelope;
pub mod clip_sound;
pub mod compositor;
pub mod core;
pub mod drivers;
pub mod dxv;
pub mod effects;
pub mod feather;
pub mod feeds;
pub mod gpu;
pub mod gpu_guard;
pub mod gpu_timing;
pub mod led_out;
pub mod memory;
pub mod mips;
pub mod prepare;
pub mod osc;
pub mod overlay;
pub mod pack;
pub mod perf;
pub mod probe;
pub mod rpc;
pub mod scene;
pub mod session;
pub mod simulate;
pub mod still;
pub mod surface;
pub mod telemetry;
pub mod video;
pub mod wall_model;
pub mod warm;
pub mod watch;
pub mod ws;

use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;

/// Re-exported so embedding hosts (the Tauri shell) match on
/// `wgpu` types against the exact wgpu version Core is built
/// with, without carrying their own dependency pin.
pub use wgpu;

/// CLI surface exposed by the standalone binary. Re-used verbatim by Tauri's
/// sidecar invocation (see `wzrd-app/src-tauri/src/engine.rs`) — there is no
/// second CLI grammar.
#[derive(Parser, Debug, Clone)]
#[command(name = "render-core", version, about = "WZRD realtime engine")]
pub struct Cli {
    /// Path to a pack directory (containing pack.json + masks/).
    /// Defaults to the `pack` field inside `--scene`.
    #[arg(long)]
    pub pack: Option<PathBuf>,

    /// Path to a scene.json (the layers file, distinct from the pack
    /// manifest).
    #[arg(long)]
    pub scene: PathBuf,

    /// Path to a project-local effects directory holding user-authored WGSL
    /// effects (D15). Defaults to `<scene_dir>/effects/` if it exists.
    #[arg(long)]
    pub effects: Option<PathBuf>,

    /// Monitor index to fullscreen onto. Defaults to the primary monitor.
    #[arg(long)]
    pub display: Option<usize>,

    /// Run as a regular window instead of borderless fullscreen.
    #[arg(long)]
    pub windowed: bool,

    /// Disable OSC ingest entirely. Clocks still tick; `audio.*` returns 0.
    #[arg(long)]
    pub no_osc: bool,

    /// UDP address the OSC receiver binds to. Default 127.0.0.1:9000.
    #[arg(long, default_value = "127.0.0.1:9000")]
    pub osc_addr: SocketAddr,

    /// Bind a JSON-RPC WebSocket server on this address (Phase 4 control
    /// surface). Tauri spawns the engine with `--ws-addr 127.0.0.1:<port>`;
    /// the headless agent path leaves this off and the engine has no
    /// control surface, only file-watcher hot-reload.
    #[arg(long)]
    pub ws_addr: Option<SocketAddr>,

    /// Cap the render loop at this many frames per second. The CPU thread
    /// sleeps between redraws so we don't outrun the GPU when the engine
    /// window is occluded (macOS Metal disables vsync for hidden surfaces,
    /// otherwise we'd freewheel at 2000+ fps and starve the readback path).
    /// `0` disables the cap entirely — useful when benchmarking pure GPU
    /// throughput.
    #[arg(long, default_value = "240")]
    pub frame_cap_hz: u32,

    /// Always-on frame profiler (`perf` / `perf_spike` channels,
    /// `perf.snapshot`). `off` removes it from the frame entirely — used to
    /// measure the monitor's own overhead.
    #[arg(long, value_enum, default_value = "on")]
    pub perf: PerfMode,

    /// Per-pass GPU timestamps for the `perf` channel's `gpu` columns
    /// (PM2): time one frame in N. A timed frame costs the render thread
    /// ~60–80 µs (wgpu encodes a query reset ahead of every timed pass),
    /// so the default samples; `1` times every frame. `0` = off (no
    /// timestamp feature requested, `gpu: null`) — the A/B switch for
    /// measuring its overhead. Ignored with `--perf off` or on adapters
    /// without `TIMESTAMP_QUERY`.
    #[arg(long, default_value_t = DEFAULT_GPU_TIMING)]
    pub gpu_timing: u32,
}

/// `--gpu-timing` default: time 1 frame in 30 (2 Hz at 60 fps — the
/// `perf` emit rate). Keeps the amortised cost at a few µs/frame and the
/// timed frames under 5 %, so they never move `cpu.work` p95.
pub const DEFAULT_GPU_TIMING: u32 = 30;

/// `--perf on|off`.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerfMode {
    #[default]
    On,
    Off,
}

/// Opt out of macOS App Nap + background timer coalescing for the lifetime
/// of the process. Without this, the moment the engine app stops being
/// frontmost (e.g. the operator clicks the Tauri shell), macOS throttles the
/// process's timers to ~100 ms granularity — the event loop's frame pacing
/// stretches from ~4 ms to ~110 ms per cycle and the render rate collapses
/// to ~9 fps even though the window is still visible. A latency-critical
/// activity assertion is the documented remedy for real-time AV processes.
///
/// Public because the collapsed Tauri shell (app-collapse Step 2) hosts the
/// render thread in its own process and needs the same opt-out.
#[cfg(target_os = "macos")]
pub fn hold_latency_critical_assertion() {
    use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};
    let info = NSProcessInfo::processInfo();
    let reason = NSString::from_str("realtime projection rendering");
    let options = NSActivityOptions::NSActivityUserInitiated
        | NSActivityOptions::NSActivityLatencyCritical;
    let token = unsafe { info.beginActivityWithOptions_reason(options, &reason) };
    // Held for the process lifetime — never end the activity.
    std::mem::forget(token);
    log::info!("macOS App Nap / timer coalescing disabled (latency-critical assertion)");
}

/// A thread's macOS quality-of-service class (`pthread_set_qos_class_self_np`):
/// it decides P- vs E-core placement and how far the scheduler lets other work
/// preempt it. A no-op elsewhere (Linux keeps the default policy).
#[derive(Clone, Copy, Debug)]
pub enum ThreadQos {
    /// The render thread: a frame is due every vsync.
    UserInteractive,
    /// Work a frame waits on soon (clip decoders).
    UserInitiated,
}

/// Set the calling thread's QoS class ([`ThreadQos`]). Not inherited: a
/// pthread starts at `QOS_CLASS_DEFAULT` whatever its creator runs at (only a
/// process's main thread starts at `USER_INTERACTIVE`), so each thread that
/// matters sets its own.
pub fn set_thread_qos(qos: ThreadQos) {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // <sys/qos.h>
        let class = match qos {
            ThreadQos::UserInteractive => 0x21,
            ThreadQos::UserInitiated => 0x19,
        };
        // SAFETY: changes only the calling thread's QoS; takes no pointers.
        let rc = unsafe { pthread_set_qos_class_self_np(class, 0) };
        if rc != 0 {
            log::warn!("could not set thread QoS {qos:?} (errno {rc})");
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = qos;
}

/// Run the engine with the provided CLI args. Blocks until the event loop
/// exits. Use this from both the standalone binary and a Tauri sidecar
/// spawn site.
pub fn run(cli: Cli) -> Result<()> {
    #[cfg(target_os = "macos")]
    hold_latency_critical_assertion();

    let event_loop = winit::event_loop::EventLoop::new().context("creating event loop")?;
    event_loop.set_control_flow(winit::event_loop::ControlFlow::Poll);

    let mut host = app::WinitHost::new(cli)?;
    event_loop
        .run_app(&mut host)
        .context("event loop terminated")?;
    Ok(())
}
