//! Automatic engine restart after a render-thread panic or a lost GPU device
//! (render-engine.md §2.14, operator-ui.md "engine down").
//!
//! The render thread reports its crash here as its last act; the restart runs
//! on the main thread (an engine boot attaches surfaces) through the same
//! `projects::open` the operator's "Restart engine" button uses: the session
//! sidecar, alignment and scene come back from disk.
//!
//! Crash-loop guard, counted over the last [`WINDOW`]:
//! 1. first crash → restart as is;
//! 2. second → restart **without** restoring the design draft (a bad draft is
//!    the likeliest repeat offender); the draft is kept beside it as
//!    `design.scene.crashed.json`;
//! 3. third → give up and leave the "Restart engine" banner to the operator.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::json;
use tauri::{AppHandle, Emitter, Manager};

use crate::AppState;

/// Crashes this close together count as one loop.
const WINDOW: Duration = Duration::from_secs(60);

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
    GiveUp,
}

fn action_for(n: usize) -> Action {
    match n {
        0 | 1 => Action::Restart,
        2 => Action::RestartWithoutDraft,
        _ => Action::GiveUp,
    }
}

/// Count this crash in the window and decide.
fn record_crash(now: Instant) -> (Action, usize) {
    let mut crashes = CRASHES.lock().unwrap_or_else(|p| p.into_inner());
    crashes.retain(|t| now.duration_since(*t) < WINDOW);
    crashes.push_back(now);
    (action_for(crashes.len()), crashes.len())
}

/// The engine `instance` (an `EngineHandle::instance_id`) died with `reason`.
/// Called from its render thread, after it marked itself not running.
pub fn engine_crashed(app: &AppHandle, instance: usize, reason: &str) {
    let (action, n) = record_crash(Instant::now());
    let (what, text) = match action {
        Action::Restart => ("restarting", format!("Engine crashed — restarting it: {reason}")),
        Action::RestartWithoutDraft => (
            "restarting_without_draft",
            format!("Engine crashed again within a minute — restarting it without the design draft: {reason}"),
        ),
        Action::GiveUp => (
            "gave_up",
            format!("Engine crashed {n} times within a minute — not restarting it; use Restart engine: {reason}"),
        ),
    };
    log::error!("ENGINE CRASH ({n} in the last {} s): {text}", WINDOW.as_secs());
    let _ = app.emit("engine:crash", json!({ "message": text, "action": what, "crashes": n }));
    if action == Action::GiveUp {
        return;
    }
    if action == Action::RestartWithoutDraft {
        SKIP_DESIGN_RESTORE.store(true, Ordering::Relaxed);
    }
    let app = app.clone();
    // Off the render thread (it is exiting; the boot joins it) and onto the
    // main thread, where engine boots run.
    let spawned = std::thread::Builder::new().name("engine-recovery".into()).spawn(move || {
        let t0 = Instant::now();
        let result = crate::on_main(&app, move |app| {
            let state = app.state::<AppState>();
            let session = state.session();
            // The operator (or a project switch) may have got there first.
            if !session.engine.as_ref().is_some_and(|e| e.instance_id() == instance) {
                log::info!("engine recovery: a newer engine is already up — skipping");
                return Ok(false);
            }
            crate::projects::open(app, &state, session.scene_path.clone()).map(|_| true)
        });
        match result {
            Ok(true) => log::warn!("engine recovery: engine back up in {} ms", t0.elapsed().as_millis()),
            Ok(false) => {}
            Err(e) => log::error!("engine recovery failed: {e}"),
        }
    });
    if let Err(e) = spawned {
        log::error!("engine recovery: could not spawn the restart thread: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crash_loop_guard_escalates_then_gives_up() {
        assert_eq!(action_for(1), Action::Restart);
        assert_eq!(action_for(2), Action::RestartWithoutDraft);
        assert_eq!(action_for(3), Action::GiveUp);
        let t0 = Instant::now();
        assert_eq!(record_crash(t0).0, Action::Restart);
        assert_eq!(record_crash(t0 + Duration::from_secs(10)).0, Action::RestartWithoutDraft);
        // A crash a minute after the others starts a fresh count.
        assert_eq!(record_crash(t0 + Duration::from_secs(75)).0, Action::Restart);
    }
}
