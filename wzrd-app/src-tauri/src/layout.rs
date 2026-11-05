//! Per-project operator-UI layout (panel sizes, arrangement, lock state):
//! `<scene_dir>/ui_layout.json`, written only by the webview
//! (`src/ui/layoutStore.ts`).
//!
//! A sibling file rather than a key in `project.json`: that file is the
//! MCP's (`wzrd_mcp/project.py` — locked canvas + spend cap). Its writers
//! do preserve unknown keys, but they read-modify-write from another
//! process, and the UI writes on every drag — two writers racing on one
//! file could silently drop the canvas lock. One writer per file, like
//! `alignment.json` / `session.json` (engine) and `decks.json` (app).
//!
//! Both commands name the project by its scene path instead of using the
//! current session: a debounced write that lands just after a project
//! switch still goes to the project it was made in.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::files;

const LAYOUT_FILE: &str = "ui_layout.json";

/// `<dir of scene_path>/ui_layout.json`; the scene file must exist, so a
/// webview can only ever write this one file name next to a real scene.
fn layout_path(scene_path: &str) -> Result<PathBuf, String> {
    let scene = Path::new(scene_path);
    if !scene.is_file() {
        return Err(format!("no scene at {scene_path}"));
    }
    let dir = scene.parent().ok_or("scene has no parent dir")?;
    Ok(dir.join(LAYOUT_FILE))
}

/// The project's layout document, or null when it has none (or it's
/// unreadable — the webview falls back to the default layout).
#[tauri::command]
pub fn ui_layout_read(scene_path: String) -> Result<Value, String> {
    Ok(files::read_json_object(&layout_path(&scene_path)?).unwrap_or(Value::Null))
}

/// Replace the project's layout document (atomic: tmp + rename).
#[tauri::command]
pub fn ui_layout_write(scene_path: String, layout: Value) -> Result<(), String> {
    if !layout.is_object() {
        return Err("layout must be a JSON object".into());
    }
    files::write_json_atomic(&layout_path(&scene_path)?, &layout)
}
