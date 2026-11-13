//! The LED link's setting (`render_core::led_out`): on/off and the
//! `host:port` the engine sends the wall's colours to.
//!
//! The shell owns it, the way `output.rs` owns the output switch, but unlike
//! the output target it **persists**, `enabled` included: per machine in
//! `settings.json` → `led_out: { enabled, target }`, so a restart mid-show
//! keeps the link. Not in `session.json`, which is per show: a project switch
//! would drop the link. Every new engine (project switch, manual restart,
//! crash restart) gets the saved value right after `Core::new`
//! ([`apply_saved`]). A `settings.json` without the key means off.
//!
//! The link's status is the engine's `connectivity` telemetry (`led` cell).

use std::time::Duration;

use render_core::led_out::{LedLink, LedSetting};
use serde_json::{json, Value};
use tauri::{AppHandle, State};

use crate::projects;
use crate::AppState;

const KEY: &str = "led_out";

/// The setting in a `settings.json` document; off with no target when the
/// key is missing or malformed (a file from before the link loads as off).
fn read(doc: &Value) -> LedSetting {
    let saved = doc.get(KEY);
    LedSetting {
        enabled: saved.and_then(|s| s.get("enabled")).and_then(Value::as_bool).unwrap_or(false),
        target: saved.and_then(|s| s.get("target")).and_then(Value::as_str).unwrap_or_default().to_string(),
    }
}

fn write(doc: &mut Value, setting: &LedSetting) {
    doc[KEY] = json!({ "enabled": setting.enabled, "target": setting.target });
}

pub fn saved(app: &AppHandle) -> LedSetting {
    read(&projects::read_settings(app))
}

/// Give a new engine the saved setting (`EngineHandle::start_in_process`).
pub fn apply_saved(app: &AppHandle, link: &LedLink) {
    let s = saved(app);
    if !s.enabled && s.target.is_empty() {
        return;
    }
    match link.set(Some(s.enabled), Some(&s.target)) {
        Ok(_) if s.enabled => log::info!("LED link on → {}", s.target),
        Ok(_) => {}
        Err(e) => log::warn!("LED link: the saved setting was refused: {e}"),
    }
}

/// Change either field, hand it to the running engine and persist it. A
/// target the engine refuses changes nothing.
pub fn set(app: &AppHandle, state: &AppState, enabled: Option<bool>, target: Option<String>) -> Result<LedSetting, String> {
    let current = saved(app);
    let next = LedSetting {
        enabled: enabled.unwrap_or(current.enabled),
        target: target.map(|t| t.trim().to_string()).unwrap_or(current.target),
    };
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
    let mut doc = projects::read_settings(app);
    write(&mut doc, &next);
    projects::write_settings(app, &doc)?;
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

    /// Old files load forever: a `settings.json` from before the link (no
    /// `led_out` key) reads as off, and what `led_set` writes reads back
    /// without touching the document's other keys.
    #[test]
    fn settings_without_the_key_read_as_off_and_a_written_setting_reads_back() {
        let mut doc = json!({ "projects_root": "/shows", "output": { "display": "EPSON PJ" } });
        assert_eq!(read(&doc), LedSetting { enabled: false, target: String::new() });
        assert_eq!(read(&json!({ "led_out": "garbage" })), LedSetting { enabled: false, target: String::new() });
        let on = LedSetting { enabled: true, target: "ledpi.local:9100".into() };
        write(&mut doc, &on);
        assert_eq!(read(&doc), on);
        assert_eq!(doc["projects_root"], "/shows");
        assert_eq!(doc["output"]["display"], "EPSON PJ");
    }
}
