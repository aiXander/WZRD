//! GPU errors that must not take the wall down (render-engine.md §2.14).
//!
//! wgpu's default uncaptured-error handler **panics**, on whichever thread made
//! the bad call, so one stray validation error (a bind group a new feature got
//! wrong, an agent shader that parses but fails on the device) used to kill the
//! render thread mid-show. [`install`] replaces it on every engine device:
//!
//! - **Uncaptured errors** (outside any error scope: resource creation on the
//!   render thread, workers) are logged (rate-limited), counted and kept as the
//!   last message. Nothing is dropped beyond what wgpu itself invalidated.
//! - **Scoped errors** (the frame guard in `core/gpu_frame.rs`, a plan build, a
//!   user pipeline compile) go through [`GpuGuard::scoped`]: same bookkeeping,
//!   and the caller decides what to drop (a frame, a leg's part, the new plan).
//! - **Device loss** sets a flag the host polls ([`GpuGuard::lost`]) and turns
//!   into an engine restart (the app) or an exit (headless).
//!
//! Strict mode (`cfg(test)`, or `WZRD_STRICT_GPU=1`) keeps the old panic, so a
//! test (or a debugging session) still fails loudly at the bad call.
//!
//! The counters are process-wide (an app restart's new engine keeps counting)
//! and ride `perf.snapshot` / the `perf` channel as `errors` ([`json`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

static VALIDATION: AtomicU64 = AtomicU64::new(0);
static OTHER: AtomicU64 = AtomicU64::new(0);
static FRAMES_DROPPED: AtomicU64 = AtomicU64::new(0);
static PLANS_REJECTED: AtomicU64 = AtomicU64::new(0);
static DEVICES_LOST: AtomicU64 = AtomicU64::new(0);
static LAST: Mutex<Option<Last>> = Mutex::new(None);
/// When the last full error line was logged, and how many were held back since.
static LOG_GATE: Mutex<Option<(Instant, u64)>> = Mutex::new(None);

/// At most one full error line per this; the rest are counted into the next.
const LOG_EVERY: Duration = Duration::from_secs(1);
/// `last` keeps this many chars (wgpu's descriptions run to a dozen lines).
const LAST_CHARS: usize = 600;

struct Last {
    message: String,
    at_ms: u64,
    context: &'static str,
}

/// One per engine device: its strictness and its device-lost state.
pub struct GpuGuard {
    strict: AtomicBool,
    lost: Mutex<Option<String>>,
    lost_flag: AtomicBool,
}

/// Replace wgpu's panicking handlers on `device`. Call once, right after
/// `request_device`.
pub fn install(device: &wgpu::Device) -> Arc<GpuGuard> {
    let strict = cfg!(test) || std::env::var("WZRD_STRICT_GPU").is_ok_and(|v| v == "1");
    let guard = Arc::new(GpuGuard {
        strict: AtomicBool::new(strict),
        lost: Mutex::new(None),
        lost_flag: AtomicBool::new(false),
    });
    {
        let guard = Arc::clone(&guard);
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let _ = guard.scoped("uncaptured", e);
        }));
    }
    {
        let guard = Arc::downgrade(&guard);
        device.set_device_lost_callback(move |reason, message| {
            // The engine dropping its own device at shutdown also lands here
            // (as `Destroyed`); nobody reads the flag by then.
            let Some(guard) = guard.upgrade() else { return };
            let text = format!("{reason:?}: {message}");
            *guard.lost.lock().unwrap_or_else(|p| p.into_inner()) = Some(text);
            guard.lost_flag.store(true, Ordering::Release);
            DEVICES_LOST.fetch_add(1, Ordering::Relaxed);
        }));
    }
    guard
}

impl GpuGuard {
    /// Tests that exercise the non-panicking path turn strictness off.
    pub fn set_strict(&self, on: bool) {
        self.strict.store(on, Ordering::Relaxed);
    }

    /// Record `error` (seen in `context`: "frame", "live leg", "plan build"…)
    /// and return its one-paragraph message. Panics in strict mode.
    pub fn scoped(&self, context: &'static str, error: wgpu::Error) -> String {
        let (counter, kind) = match &error {
            wgpu::Error::Validation { .. } => (&VALIDATION, "validation"),
            wgpu::Error::OutOfMemory { .. } => (&OTHER, "out of memory"),
            wgpu::Error::Internal { .. } => (&OTHER, "internal"),
        };
        let full = error.to_string();
        if self.strict.load(Ordering::Relaxed) {
            panic!("wgpu {kind} error in {context} (strict GPU mode): {full}");
        }
        counter.fetch_add(1, Ordering::Relaxed);
        let message = squash(&full);
        let now = Instant::now();
        let held = {
            let mut gate = LOG_GATE.lock().unwrap_or_else(|p| p.into_inner());
            match gate.as_mut() {
                Some((at, held)) if now.duration_since(*at) < LOG_EVERY => {
                    *held += 1;
                    None
                }
                _ => {
                    let held = gate.as_ref().map_or(0, |g| g.1);
                    *gate = Some((now, 0));
                    Some(held)
                }
            }
        };
        if let Some(held) = held {
            let more = if held > 0 { format!(" (+{held} more since the last line)") } else { String::new() };
            log::error!("GPU {kind} error in {context}{more} — the engine keeps running: {full}");
        }
        *LAST.lock().unwrap_or_else(|p| p.into_inner()) =
            Some(Last { message: message.clone(), at_ms: wall_ms(), context });
        message
    }

    /// The device is gone (driver reset, GPU timeout, `destroy`): every later
    /// GPU call is a no-op, so the host restarts the engine.
    pub fn lost(&self) -> Option<String> {
        if !self.lost_flag.load(Ordering::Acquire) {
            return None;
        }
        self.lost.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

pub fn note_frame_dropped() {
    FRAMES_DROPPED.fetch_add(1, Ordering::Relaxed);
}

pub fn note_plan_rejected() {
    PLANS_REJECTED.fetch_add(1, Ordering::Relaxed);
}

/// Every GPU error so far (validation + out-of-memory + internal): a cheap
/// "anything new?" check for the per-frame surfacing.
pub fn error_count() -> u64 {
    VALIDATION.load(Ordering::Relaxed) + OTHER.load(Ordering::Relaxed)
}

/// The last error's message, if any.
pub fn last_message() -> Option<String> {
    LAST.lock().unwrap_or_else(|p| p.into_inner()).as_ref().map(|l| l.message.clone())
}

/// `perf.snapshot.errors`.
pub fn json() -> Value {
    let last = LAST.lock().unwrap_or_else(|p| p.into_inner());
    json!({
        "gpu_validation": VALIDATION.load(Ordering::Relaxed),
        "gpu_other": OTHER.load(Ordering::Relaxed),
        "frames_dropped": FRAMES_DROPPED.load(Ordering::Relaxed),
        "plans_rejected": PLANS_REJECTED.load(Ordering::Relaxed),
        "devices_lost": DEVICES_LOST.load(Ordering::Relaxed),
        "last": last.as_ref().map(|l| json!({ "message": l.message, "context": l.context, "at_ms": l.at_ms })),
    })
}

/// wgpu's tree-shaped description on one line, bounded.
fn squash(full: &str) -> String {
    let mut out = String::with_capacity(full.len().min(LAST_CHARS));
    for part in full.lines().map(str::trim).filter(|l| !l.is_empty() && *l != "Validation Error" && *l != "Caused by:") {
        if !out.is_empty() {
            out.push_str(" · ");
        }
        out.push_str(part);
        if out.len() >= LAST_CHARS {
            let mut cut = LAST_CHARS;
            while !out.is_char_boundary(cut) {
                cut -= 1;
            }
            out.truncate(cut);
            out.push('…');
            break;
        }
    }
    out
}

/// The value of a ready future (wgpu's native `pop_error_scope` resolves at
/// once), without pulling in an executor or allocating a waker per frame.
pub fn ready<F: std::future::Future>(f: F) -> Option<F::Output> {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    match f.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(v) => Some(v),
        std::task::Poll::Pending => None,
    }
}

/// Run `f` under a validation scope on `device`; the error it raised, if any.
pub fn scope<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (T, Option<wgpu::Error>) {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let out = f();
    (out, ready(scope.pop()).flatten())
}

fn wall_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squash_keeps_one_bounded_line() {
        let full = "Validation Error\n\nCaused by:\n  In a CommandEncoder\n    In a clear_buffer command\n      Buffer offset 1 is not aligned\n";
        assert_eq!(squash(full), "In a CommandEncoder · In a clear_buffer command · Buffer offset 1 is not aligned");
        let long = "x".repeat(2000);
        assert!(squash(&long).chars().count() <= LAST_CHARS + 1);
    }

    #[test]
    fn ready_resolves_a_ready_future() {
        assert_eq!(ready(std::future::ready(7)), Some(7));
        assert_eq!(ready(std::future::pending::<u8>()), None);
    }
}
