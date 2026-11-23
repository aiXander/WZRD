//! The LED link's setting (`render_core::led_out`): on/off and the
//! `host:port` the engine sends the wall's colours to.
//!
//! The shell owns it, the way `output.rs` owns the output switch. Only the
//! **target** persists, per machine in `settings.json` → `led_out: { target }`
//! (never in the repo: the operator types the controller's IP in the lamp's
//! popover). **On/off never persists**: every launch starts with the link off
//! and the operator turns it on from the lamp, so WZRD never sprays packets at
//! a rig that isn't there. Within one run of the app it holds: every new
//! engine (project switch, manual restart, crash restart) gets the current
//! setting right after `Core::new` ([`apply_saved`]). An old `settings.json`
//! with `enabled: true` is read for its target only.
//!
//! The link's status is the engine's `connectivity` telemetry (`led` cell).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use render_core::led_out::{LedLink, LedSetting};
use serde_json::{json, Value};
use tauri::{AppHandle, State};

use crate::projects;
use crate::AppState;

const KEY: &str = "led_out";

/// On/off for this run of the app only (see the module doc).
static ON: AtomicBool = AtomicBool::new(false);

/// The saved target in a `settings.json` document; '' when the key is
/// missing or malformed.
fn read_target(doc: &Value) -> String {
    doc.get(KEY).and_then(|s| s.get("target")).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn write_target(doc: &mut Value, target: &str) {
    doc[KEY] = json!({ "target": target });
}

pub fn saved(app: &AppHandle) -> LedSetting {
    LedSetting { enabled: ON.load(Ordering::Relaxed), target: read_target(&projects::read_settings(app)) }
}

/// Give a new engine the current setting (`EngineHandle::start_in_process`):
/// nothing at launch, the running link after a restart within the run.
pub fn apply_saved(app: &AppHandle, link: &LedLink) {
    let s = saved(app);
    if !s.enabled {
        return;
    }
    match link.set(Some(true), Some(&s.target)) {
        Ok(_) => log::info!("LED link on → {}", s.target),
        Err(e) => log::warn!("LED link: the setting was refused: {e}"),
    }
}

/// Change either field and hand it to the running engine; the target is
/// saved, on/off is not. A target the engine refuses changes nothing.
pub fn set(app: &AppHandle, state: &AppState, enabled: Option<bool>, target: Option<String>) -> Result<LedSetting, String> {
    let current = saved(app);
    let next = LedSetting {
        enabled: enabled.unwrap_or(current.enabled),
        target: target.map(|t| t.trim().to_string()).unwrap_or_else(|| current.target.clone()),
    };
    if next.enabled && next.target.is_empty() {
        return Err("Give the LED controller's IP address first.".into());
    }
    match state.session().engine.as_ref() {
        // Inline in the engine: no wait on the render thread.
        Some(engine) => {
            engine
                .request("led.set", json!({ "enabled": next.enabled, "target": next.target }), Duration::from_secs(2))
                .map_err(|e| format!("{e:#}"))?;
        }
        // No engine (a failed boot): still check the target, on a link that never starts.
        None => {
            LedLink::new().set(None, Some(&next.target))?;
        }
    }
    ON.store(next.enabled, Ordering::Relaxed);
    if next.target != current.target {
        let mut doc = projects::read_settings(app);
        write_target(&mut doc, &next.target);
        projects::write_settings(app, &doc)?;
    }
    Ok(next)
}

#[tauri::command]
pub fn led_get(app: AppHandle) -> LedSetting {
    saved(&app)
}

#[tauri::command]
pub fn led_set(
    app: AppHandle,
    state: State<'_, AppState>,
    enabled: Option<bool>,
    target: Option<String>,
) -> Result<LedSetting, String> {
    set(&app, &state, enabled, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The link never comes back on by itself: a `settings.json` saved while
    /// it was on (`enabled: true`) yields only its target, and writing a
    /// target keeps the document's other keys and drops the old flag.
    #[test]
    fn a_saved_on_flag_is_ignored_and_only_the_target_is_written() {
        let mut doc = json!({
            "projects_root": "/shows",
            "led_out": { "enabled": true, "target": "ledpi.local:9100" },
        });
        assert_eq!(read_target(&doc), "ledpi.local:9100");
        assert_eq!(read_target(&json!({ "led_out": "garbage" })), "");
        write_target(&mut doc, "ledpi.local");
        assert_eq!(doc["led_out"], json!({ "target": "ledpi.local" }));
        assert_eq!(doc["projects_root"], "/shows");
    }
}
