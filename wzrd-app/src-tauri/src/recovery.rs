//! Automatic engine restart after a render-thread panic or a lost GPU device
//! (render-engine.md §2.14, operator-ui.md "engine down").
//!
//! The render thread reports its crash here as its last act; the restart runs
//! on the main thread (an engine boot attaches surfaces) through the same
//! `projects::open_with` the operator's "Restart engine" button uses: session and
//! alignment come back from disk, and both legs as the crashed engine held them
//! (`autosave::keep_legs`), so the wall resumes what it played.
//!
//! Crash-loop guard, counted over the last [`WINDOW`]:
//! 1. first crash → restart as is;
//! 2. second → restart **without** restoring the design draft (a bad draft is
//!    the likeliest repeat offender); the draft is kept beside it as
//!    `design.scene.crashed.json`;
//! 3. third → stop hammering: leave the "Restart engine" banner up and try
//!    again after [`RETRY_AFTER`], for a show nobody is watching.
//!
//! A restart that itself fails (the GPU or a port not back yet) is retried on
//! that same pause until an engine runs.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::json;
use tauri::{AppHandle, Emitter, Manager};

use crate::AppState;

/// Crashes this close together count as one loop.
const WINDOW: Duration = Duration::from_secs(60);
/// The pause before another try, after a crash loop or a failed restart.
const RETRY_AFTER: Duration = Duration::from_secs(60);

static CRASHES: Mutex<VecDeque<Instant>> = Mutex::new(VecDeque::new());
/// Read (and cleared) by the next engine boot.
static SKIP_DESIGN_RESTORE: AtomicBool = AtomicBool::new(false);

/// The next boot skips the design-draft restore (consumes the request).
pub fn take_skip_design_restore() -> bool {
    SKIP_DESIGN_RESTORE.swap(false, Ordering::Relaxed)
}

/// What to do about the `n`-th crash inside [`WINDOW`].
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Action {
    Restart,
    RestartWithoutDraft,
    /// A crash loop: only after [`RETRY_AFTER`].
    Later,
}

fn action_for(n: usize) -> Action {
    match n {
        0 | 1 => Action::Restart,
        2 => Action::RestartWithoutDraft,
        _ => Action::Later,
    }
}

/// Count this crash in the window and decide.
fn record_crash(now: Instant) -> (Action, usize) {
    let mut crashes = CRASHES.lock().unwrap_or_else(|p| p.into_inner());
    crashes.retain(|t| now.duration_since(*t) < WINDOW);
    crashes.push_back(now);
    (action_for(crashes.len()), crashes.len())
}

/// The engine died with `reason`. Called from its render thread, after it marked
/// itself not running.
pub fn engine_crashed(app: &AppHandle, reason: &str) {
    let (action, n) = record_crash(Instant::now());
    let (what, text) = match action {
        Action::Restart => ("restarting", format!("Engine crashed — restarting it: {reason}")),
        Action::RestartWithoutDraft => (
            "restarting_without_draft",
            format!("Engine crashed again within a minute — restarting it without the design draft: {reason}"),
        ),
        Action::Later => (
            "gave_up",
            format!(
                "Engine crashed {n} times within a minute — trying again in {} s, or use Restart engine: {reason}",
                RETRY_AFTER.as_secs()
            ),
        ),
    };
    log::error!("ENGINE CRASH ({n} in the last {} s): {text}", WINDOW.as_secs());
    let _ = app.emit("engine:crash", json!({ "message": text, "action": what, "crashes": n }));
    let app = app.clone();
    // Off the render thread (it is exiting; the boot joins it) and onto the
    // main thread, where engine boots run.
    let spawned = std::thread::Builder::new().name("engine-recovery".into()).spawn(move || {
        if action == Action::Later {
            std::thread::sleep(RETRY_AFTER);
        }
        loop {
            let t0 = Instant::now();
            match crate::on_main(&app, move |app| restart(app, action != Action::Restart)) {
                Ok(true) => return log::warn!("engine recovery: engine back up in {} ms", t0.elapsed().as_millis()),
                Ok(false) => return,
                Err(e) => log::error!("engine recovery failed, next try in {} s: {e}", RETRY_AFTER.as_secs()),
            }
            std::thread::sleep(RETRY_AFTER);
        }
    });
    if let Err(e) = spawned {
        log::error!("engine recovery: could not spawn the restart thread: {e}");
    }
}

/// Boot the open show again; `false` when an engine already runs (the operator,
/// a project switch or another recovery got there first). Main thread.
fn restart(app: &AppHandle, skip_draft: bool) -> Result<bool, String> {
    let state = app.state::<AppState>();
    let session = state.session();
    if session.engine.as_ref().is_some_and(|e| e.status().running) {
        log::info!("engine recovery: an engine is already up — skipping");
        return Ok(false);
    }
    if skip_draft {
        SKIP_DESIGN_RESTORE.store(true, Ordering::Relaxed);
    }
    let scene = session.scene_path.clone();
    crate::projects::open_with(app, &state, scene, || crate::autosave::keep_legs(&session)).map(|_| true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crash_loop_guard_escalates_then_waits() {
        assert_eq!(action_for(1), Action::Restart);
        assert_eq!(action_for(2), Action::RestartWithoutDraft);
        assert_eq!(action_for(3), Action::Later);
        let t0 = Instant::now();
        assert_eq!(record_crash(t0).0, Action::Restart);
        assert_eq!(record_crash(t0 + Duration::from_secs(10)).0, Action::RestartWithoutDraft);
        // A crash a minute after the others starts a fresh count.
        assert_eq!(record_crash(t0 + Duration::from_secs(75)).0, Action::Restart);
    }
}
