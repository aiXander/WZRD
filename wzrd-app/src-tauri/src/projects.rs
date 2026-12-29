//! Project switcher + "restart engine" (gig plan A1, D13).
//!
//! The engine's scene dir (watcher, `effects/`, pack, `session.json`,
//! `alignment.json`) is fixed at boot and `scene.load` only takes JSON, so
//! switching projects = tear the in-process engine down and boot a new one
//! on the other scene path. A restart is the same move on the current path
//! (the one-click recovery after an engine crash).
//!
//! A project is a folder under the projects root (`WZRD_PROJECTS_ROOT`,
//! else settings.json `projects_root`, else `<repo>/projects`) that holds a
//! `scene.json`. Recently opened scenes — which may live anywhere, e.g. the
//! render-core examples — are kept in a per-machine `settings.json` in the
//! Tauri app config dir (`~/Library/Application Support/build.gigabrain.wzrd/`
//! on macOS). Other keys in that file are preserved (MIDI's machine default
//! lands there later).

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::engine::EngineHandle;
use crate::{files, AppState, Session};

const RECENT_MAX: usize = 12;

pub(crate) fn settings_path(app: &AppHandle) -> Option<PathBuf> {
    app.path()
        .app_config_dir()
        .ok()
        .map(|d| d.join("settings.json"))
}

/// The settings document; `{}` when missing or unreadable.
pub fn read_settings(app: &AppHandle) -> Value {
    settings_path(app)
        .and_then(|p| files::read_json_object(&p))
        .unwrap_or_else(|| json!({}))
}

/// Atomic write (tmp + rename) so a crash mid-write never corrupts it.
pub(crate) fn write_settings(app: &AppHandle, doc: &Value) -> Result<(), String> {
    let path = settings_path(app).ok_or("no app config dir")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{e}"))?;
    }
    files::write_json_atomic(&path, doc)
}

pub fn projects_root(app: &AppHandle) -> PathBuf {
    if let Ok(p) = std::env::var("WZRD_PROJECTS_ROOT") {
        return PathBuf::from(p);
    }
    if let Some(p) = read_settings(app).get("projects_root").and_then(Value::as_str) {
        return PathBuf::from(p);
    }
    // <repo>/projects — the MCP's default root (wzrd_mcp/project.py).
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = repo.join("projects");
    root.canonicalize().unwrap_or(root)
}

fn recent(app: &AppHandle) -> Vec<(PathBuf, u64)> {
    read_settings(app)
        .get("recent")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|e| {
                    Some((
                        PathBuf::from(e.get("scene")?.as_str()?),
                        e.get("opened_ms").and_then(Value::as_u64).unwrap_or(0),
                    ))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The most recently opened scene that still exists — the boot default
/// when neither `WZRD_SCENE` nor `--scene` is given.
pub fn last_opened(app: &AppHandle) -> Option<PathBuf> {
    recent(app).into_iter().map(|(p, _)| p).find(|p| p.is_file())
}

/// The example show the repo ships (`library/shows/fey`: surface photo,
/// regions, depth, conditioning maps, generator decks). The boot default when
/// nothing was ever opened: copied once into the projects root, so the show the
/// operator edits is that copy and the tracked folder stays as shipped. A show
/// already there under that name opens as it is.
const EXAMPLE_SHOW: &str = "fey";

pub fn example_show(app: &AppHandle) -> Option<PathBuf> {
    let to = projects_root(app).join(EXAMPLE_SHOW);
    if !to.join("scene.json").is_file() {
        let from = crate::hub::repo_dir().join("library/shows").join(EXAMPLE_SHOW);
        if let Err(e) = files::copy_dir(&from, &to) {
            log::warn!("could not copy the example show to {}: {e}", to.display());
            return None;
        }
        log::info!("first run: copied the example show to {}", to.display());
    }
    Some(to.join("scene.json"))
}

/// One `settings.json` `recent` entry.
fn recent_entry(scene: &Path, opened_ms: u64) -> Value {
    json!({ "scene": scene.to_string_lossy(), "opened_ms": opened_ms })
}

fn record_recent(app: &AppHandle, scene: &Path) {
    let mut list: Vec<Value> = vec![recent_entry(scene, files::now_ms())];
    for (p, t) in recent(app) {
        if p != scene && list.len() < RECENT_MAX {
            list.push(recent_entry(&p, t));
        }
    }
    let mut doc = read_settings(app);
    doc["schema"] = json!(1);
    doc["recent"] = Value::Array(list);
    if let Err(e) = write_settings(app, &doc) {
        log::warn!("could not record recent project: {e}");
    }
}

/// Folder name for a project's `scene.json`; `<stem> · <folder>` for any
/// other scene file (e.g. `phase3_smoke · examples`).
fn display_name(scene: &Path) -> String {
    let dir = scene
        .parent()
        .and_then(Path::file_name)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let file = scene
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if file == "scene.json" {
        dir
    } else {
        let stem = file.trim_end_matches(".json").trim_end_matches(".scene");
        format!("{stem} · {dir}")
    }
}

/// A folder (→ its `scene.json`) or a scene file, canonicalised.
fn resolve_scene(raw: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(raw);
    let p = if p.is_dir() { p.join("scene.json") } else { p };
    if !p.is_file() {
        return Err(format!("no scene at {}", p.display()));
    }
    Ok(p.canonicalize().unwrap_or(p))
}

fn session_info(s: &Session) -> Value {
    json!({
        "name": display_name(&s.scene_path),
        "scene_path": s.scene_path.to_string_lossy(),
        "dir": s.scene_dir().to_string_lossy(),
        "running": s.engine.as_ref().is_some_and(|e| e.status().running),
        "error": s.boot_error.clone()
            .or_else(|| s.engine.as_ref().and_then(|e| e.status().last_error)),
    })
}

fn boot(app: &AppHandle, state: &AppState, scene: &Path) -> Result<EngineHandle, String> {
    EngineHandle::start_in_process(app.clone(), &state.windows, scene.to_path_buf(), |bus| {
        crate::set_log_bus(bus)
    })
    .map_err(|e| format!("{e:#}"))
}

/// Tear the current engine down and boot one on `scene`. If that fails the
/// previous project is booted again so the wall isn't left dark; the error
/// still comes back. Main thread only (surface attach).
pub fn open(app: &AppHandle, state: &AppState, scene: PathBuf) -> Result<Value, String> {
    open_with(app, state, scene, || {})
}

/// `open`, running `while_down` between the old engine's exit (its session and
/// alignment are saved by then) and the new boot.
pub fn open_with(
    app: &AppHandle,
    state: &AppState,
    scene: PathBuf,
    while_down: impl FnOnce(),
) -> Result<Value, String> {
    let _guard = state.switching.lock().map_err(|_| "switch lock poisoned")?;
    let t0 = Instant::now();
    let prev = state.session();
    if let Some(engine) = prev.engine.as_ref() {
        // Same teardown as app exit: session + alignment saved, GPU context
        // dropped, WS/OSC ports released before this returns.
        engine.shutdown();
    }
    while_down();
    let result = match boot(app, state, &scene) {
        Ok(engine) => {
            state.set_session(Session::new(scene.clone(), Ok(engine)));
            record_recent(app, &scene);
            Ok(())
        }
        Err(e) => {
            log::error!("could not open {}: {e}", scene.display());
            let had_engine = prev.engine.is_some();
            let back = (had_engine && prev.scene_path != scene)
                .then(|| boot(app, state, &prev.scene_path));
            match back {
                Some(Ok(engine)) => {
                    state.set_session(Session::new(prev.scene_path.clone(), Ok(engine)));
                    Err(format!(
                        "could not open {}: {e} — still on {}",
                        display_name(&scene),
                        display_name(&prev.scene_path)
                    ))
                }
                _ => {
                    state.set_session(Session::new(scene.clone(), Err(e.clone())));
                    Err(e)
                }
            }
        }
    };
    let s = state.session();
    let mut info = session_info(&s);
    info["elapsed_ms"] = json!(t0.elapsed().as_millis() as u64);
    log::info!(
        "project {} {} in {} ms",
        info["name"].as_str().unwrap_or("?"),
        if result.is_ok() { "opened" } else { "kept" },
        t0.elapsed().as_millis()
    );
    let _ = app.emit("engine:project", &info);
    app.state::<crate::autosave::Autosave>().project_opened();
    result.map(|()| info)
}

/// The folder deleting `scene` would remove, or `None` when it isn't safe to:
/// only a `scene.json` directly in a folder directly under the projects root.
/// A recent scene elsewhere (e.g. `render-core/examples/x.scene.json`) shares
/// its folder with things that aren't a show, and the open show — or a recent
/// scene file living inside the folder — is in use by the engine.
fn deletable_dir(root: &Path, scene: &Path, current: &Path) -> Option<PathBuf> {
    if scene.file_name()? != "scene.json" {
        return None;
    }
    let dir = scene.parent()?;
    (dir.parent()? == root && !current.starts_with(dir)).then(|| dir.to_path_buf())
}

/// To the macOS Trash, so a mistaken delete is one Finder "Put Back" away.
#[cfg(target_os = "macos")]
fn move_to_trash(path: &Path) -> Result<(), String> {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send, rc::autoreleasepool};
    use objc2_foundation::NSString;
    autoreleasepool(|_| unsafe {
        let ns_path = NSString::from_str(&path.to_string_lossy());
        let url: *mut AnyObject = msg_send![class!(NSURL), fileURLWithPath: &*ns_path];
        let fm: *mut AnyObject = msg_send![class!(NSFileManager), defaultManager];
        let resulting: *mut *mut AnyObject = std::ptr::null_mut();
        let mut err: *mut AnyObject = std::ptr::null_mut();
        let ok: bool = msg_send![fm, trashItemAtURL: url, resultingItemURL: resulting, error: &mut err];
        if ok {
            return Ok(());
        }
        let why: *mut NSString = msg_send![err, localizedDescription];
        Err((*why).to_string())
    })
}

#[cfg(not(target_os = "macos"))]
fn move_to_trash(_path: &Path) -> Result<(), String> {
    Err("moving a show to the Trash is only implemented on macOS".into())
}

/// Move a closed show's folder to the Trash and drop its recents.
#[tauri::command]
pub fn project_delete(
    app: AppHandle,
    state: State<AppState>,
    scene_path: String,
) -> Result<(), String> {
    let _guard = state.switching.lock().map_err(|_| "switch lock poisoned")?;
    let scene = resolve_scene(&scene_path)?;
    let root = projects_root(&app);
    let root = root.canonicalize().unwrap_or(root);
    let current = state.session().scene_path.clone();
    let current = current.canonicalize().unwrap_or(current);
    let dir = deletable_dir(&root, &scene, &current).ok_or_else(|| {
        format!(
            "{} can't be deleted: it's open, or not a show folder in the projects root",
            display_name(&scene)
        )
    })?;
    move_to_trash(&dir)?;
    let kept: Vec<Value> = recent(&app)
        .into_iter()
        .filter(|(p, _)| !p.starts_with(&dir))
        .map(|(p, t)| recent_entry(&p, t))
        .collect();
    let mut doc = read_settings(&app);
    doc["recent"] = Value::Array(kept);
    if let Err(e) = write_settings(&app, &doc) {
        log::warn!("could not update recent projects: {e}");
    }
    log::info!("project {} moved to the Trash", dir.display());
    Ok(())
}

/// Async: a directory walk + settings reads, off the main thread.
#[tauri::command(async)]
pub fn projects_list(app: AppHandle, state: State<AppState>) -> Value {
    let root = projects_root(&app);
    let canon_root = root.canonicalize().unwrap_or_else(|_| root.clone());
    let current = state.session().scene_path.clone();
    let canon_current = current.canonicalize().unwrap_or_else(|_| current.clone());
    let recent = recent(&app);
    let mut scenes: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&root) {
        for e in entries.flatten() {
            let scene = e.path().join("scene.json");
            if scene.is_file() {
                scenes.push(scene.canonicalize().unwrap_or(scene));
            }
        }
    }
    for (p, _) in &recent {
        if p.is_file() && !scenes.contains(p) {
            scenes.push(p.clone());
        }
    }
    if current.is_file() && !scenes.contains(&current) {
        scenes.push(current.clone());
    }
    let mut out: Vec<Value> = scenes
        .iter()
        .map(|p| {
            let opened = recent.iter().find(|(r, _)| r == p).map(|(_, t)| *t);
            json!({
                "name": display_name(p),
                "scene_path": p.to_string_lossy(),
                "dir": p.parent().map(|d| d.to_string_lossy().into_owned()),
                "opened_ms": opened,
                "current": *p == current,
                "in_root": p.starts_with(&root),
                "deletable": deletable_dir(&canon_root, p, &canon_current).is_some(),
            })
        })
        .collect();
    // Recent first (newest on top), then the rest by name.
    out.sort_by(|a, b| {
        let ta = a["opened_ms"].as_u64();
        let tb = b["opened_ms"].as_u64();
        tb.cmp(&ta).then_with(|| {
            a["name"]
                .as_str()
                .unwrap_or("")
                .to_lowercase()
                .cmp(&b["name"].as_str().unwrap_or("").to_lowercase())
        })
    });
    json!({ "root": root.to_string_lossy(), "projects": out })
}

#[tauri::command]
pub fn project_current(state: State<AppState>) -> Value {
    session_info(&state.session())
}

#[tauri::command]
pub fn project_open(
    app: AppHandle,
    state: State<AppState>,
    scene_path: String,
) -> Result<Value, String> {
    let scene = resolve_scene(&scene_path)?;
    open(&app, &state, scene)
}

/// Re-boot the engine on the current scene — the crash recovery button.
#[tauri::command]
pub fn engine_restart(app: AppHandle, state: State<AppState>) -> Result<Value, String> {
    let scene = state.session().scene_path.clone();
    if !scene.is_file() {
        return Err("no project open — pick one from the project menu".into());
    }
    let session = state.session();
    let crashed = session.engine.as_ref().is_some_and(|e| !e.status().running);
    open_with(&app, &state, scene, || {
        if crashed {
            crate::autosave::keep_legs(&session);
        }
    })
}
