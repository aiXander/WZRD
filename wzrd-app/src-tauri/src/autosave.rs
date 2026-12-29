//! Rollback snapshot: every 120 s, the open show's state in one file,
//! `<show>/.wzrd/autosave.json`, restorable from the project menu.
//!
//! `scene.json` already saves itself within a second of every edit, so this
//! isn't about unsaved work. It is the state from a little while ago, for when
//! the current state is what's broken, and the only place the scene that was
//! **live on the wall** reaches disk: a plain reboot brings both legs up from
//! the design side. Restoring puts live back into `scene.json` and design into
//! the draft, which is exactly how the engine boots two different legs.
//!
//! Costs nothing on the hot paths: a utility-QoS thread of its own, never the
//! render thread or the webview. Show files come from disk; the live scene is
//! a read of the engine's `SwapValue` (`scene.getState` is an inline RPC, no
//! engine command). An unchanged show writes nothing. No fsync: an app crash
//! can't lose what the OS already has, and a sync could stall on a busy disk.
//!
//! The snapshot is only replaced once the show has changed since it was opened
//! and while the engine runs, so relaunching after a crash can't overwrite the
//! state you came back to restore.
//!
//! Not in it: media and pack masks (generated once, referenced by path), the
//! hub's `project.json` / `assets.json`, and the show's `effects/` folder: the
//! engine plays the shared `~/WZRD/effects`, so that copy is nothing a rollback
//! needs. Only a show that plays its own folder (a `.local` marker, the test
//! scenes) keeps its effects in the snapshot. A snapshot from before that
//! carries `effects/` still restores; its effect files are written back only
//! into such a show. A restore never deletes: files made since the snapshot
//! stay (an old snapshot that names `looks/` files still writes them back).
//! It first keeps what it replaces in `.wzrd/autosave.before-restore.json` (by hand: nothing reads that back).

use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{AppHandle, Manager, State};

use crate::files::{self, DESIGN_DRAFT as DRAFT};
use crate::{effects_home, projects, AppState, Session};

const INTERVAL: Duration = Duration::from_secs(120);
const SNAPSHOT: &str = ".wzrd/autosave.json";
const BEFORE_RESTORE: &str = ".wzrd/autosave.before-restore.json";
/// Show state at the root, each with one writer in this process.
const ROOT_FILES: &[&str] = &["session.json", "alignment.json", "decks.json"];
const SETTING: &str = "autosave";
/// The show's own effect folder, as snapshot keys start.
const EFFECTS: &str = "effects/";

#[derive(Serialize, Deserialize, Clone, Hash)]
struct Snapshot {
    /// Goes to `scene.json`: the leg a reboot brings up live.
    live: String,
    /// Goes to the draft: the leg a reboot restores into design.
    design: String,
    /// Show-relative path → contents.
    files: BTreeMap<String, String>,
}

fn is_json(text: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok()
}

/// One file into the snapshot. A `.json` that doesn't parse stays out: it may
/// be mid-write, and a broken file is no state to roll back to.
fn add_file(files: &mut BTreeMap<String, String>, dir: &Path, rel: String) {
    if let Ok(text) = std::fs::read_to_string(dir.join(&rel)) {
        if !rel.ends_with(".json") || is_json(&text) {
            files.insert(rel, text);
        }
    }
}

/// Names of the entries directly under `dir` (empty when it doesn't exist).
fn names(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .map(|it| it.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect())
        .unwrap_or_default()
}

/// The show as it stands. `live` is the engine's live leg, `None` without an
/// engine (then `scene.json`, what a reboot would bring up). A scene that
/// doesn't parse refuses the whole snapshot: better to keep the last one.
fn collect(scene_path: &Path, live: Option<String>) -> Result<Snapshot, String> {
    let dir = scene_path.parent().ok_or("scene has no folder")?;
    let scene = std::fs::read_to_string(scene_path).map_err(|e| format!("{}: {e}", scene_path.display()))?;
    let design = std::fs::read_to_string(dir.join(DRAFT)).unwrap_or_else(|_| scene.clone());
    let live = live.unwrap_or(scene);
    if !is_json(&design) || !is_json(&live) {
        return Err("the scene doesn't parse right now".into());
    }
    let mut files = BTreeMap::new();
    for f in ROOT_FILES {
        add_file(&mut files, dir, (*f).to_string());
    }
    if effects_home::plays_own(scene_path) {
        for fx in names(&dir.join(EFFECTS)) {
            add_file(&mut files, dir, format!("{EFFECTS}{fx}/shader.wgsl"));
            add_file(&mut files, dir, format!("{EFFECTS}{fx}/descriptor.json"));
        }
    }
    for pack in names(&dir.join("packs")) {
        add_file(&mut files, dir, format!("packs/{pack}/identity.json"));
    }
    Ok(Snapshot { live, design, files })
}

/// `files::write_atomic`, creating the folder first (a restore may bring back
/// a look or effect folder that is gone).
fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    files::write_atomic(path, text)
}

fn save(path: &Path, snap: &Snapshot) -> Result<usize, String> {
    let text = serde_json::to_string(snap).map_err(|e| e.to_string())?;
    write_atomic(path, &text)?;
    Ok(text.len())
}

fn read_snapshot(path: &Path) -> Result<Snapshot, String> {
    let text = std::fs::read_to_string(path).map_err(|_| "No autosave for this show yet".to_string())?;
    serde_json::from_str(&text).map_err(|e| format!("the autosave is unreadable: {e}"))
}

/// Put a snapshot's state back. The engine must be down: it saves its session
/// on exit and watches the scene. An older snapshot's `effects/` files go back
/// only into a show that plays its own folder: elsewhere nothing reads them, and
/// writing them would bring back effect folders the show no longer has.
fn apply(snap: &Snapshot, scene_path: &Path) -> Result<(), String> {
    let dir = scene_path.parent().ok_or("scene has no folder")?;
    let own_effects = effects_home::plays_own(scene_path);
    write_atomic(scene_path, &snap.live)?;
    write_atomic(&dir.join(DRAFT), &snap.design)?;
    for (rel, text) in &snap.files {
        // Stays inside the show, whatever a shared project folder carries.
        if !Path::new(rel).components().all(|c| matches!(c, Component::Normal(_))) {
            return Err(format!("the autosave names an unsafe path: {rel}"));
        }
        if rel.starts_with(EFFECTS) && !own_effects {
            continue;
        }
        write_atomic(&dir.join(rel), text)?;
    }
    Ok(())
}

fn fingerprint(snap: &Snapshot) -> u64 {
    let mut h = DefaultHasher::new();
    snap.hash(&mut h);
    h.finish()
}

fn live_scene(session: &Session) -> Option<String> {
    leg_scene(session, "live")
}

/// One leg's scene as the engine last held it. An inline read, so a crashed
/// engine still answers.
fn leg_scene(session: &Session, leg: &str) -> Option<String> {
    let reply = session.engine.as_ref()?.request("scene.getState", json!({ "leg": leg }), Duration::from_secs(1));
    reply.ok()?.get("json")?.as_str().map(str::to_string)
}

/// Before a crashed engine boots again (`recovery.rs`): what played goes to
/// `scene.json` and the draft to its own file, so each leg comes back as it was.
/// `scene.json` alone holds the operator's draft (cues included) and never an
/// agent's wall edits, so booting on it changes the wall. The engine must be down.
pub fn keep_legs(session: &Session) {
    let dir = session.scene_dir();
    // The draft first: with the wall's scene in `scene.json`, it is the only copy.
    for (leg, path) in [("design", dir.join(DRAFT)), ("live", session.scene_path.clone())] {
        let Some(text) = leg_scene(session, leg).filter(|t| is_json(t)) else { return };
        if let Err(e) = write_atomic(&path, &text) {
            log::warn!("recovery: the {leg} scene was not kept: {e}");
            return;
        }
    }
}

/// Managed state: the on/off switch and the worker's wake-up.
pub struct Autosave {
    enabled: AtomicBool,
    opened: Mutex<Sender<()>>,
}

impl Autosave {
    /// Start the worker; on unless settings.json says `"autosave": false`.
    pub fn start(app: &AppHandle) -> Self {
        let enabled = projects::read_settings(app).get(SETTING).and_then(Value::as_bool).unwrap_or(true);
        let (tx, rx) = mpsc::channel();
        let handle = app.clone();
        let spawned = std::thread::Builder::new().name("autosave".into()).spawn(move || {
            lower_priority();
            // Fingerprint of the show when last seen; survives only per project.
            let mut seen = None;
            let mut due = Instant::now() + INTERVAL;
            loop {
                let opened = match rx.recv_timeout(due.saturating_duration_since(Instant::now())) {
                    Ok(()) => true,
                    Err(RecvTimeoutError::Timeout) => false,
                    Err(RecvTimeoutError::Disconnected) => return,
                };
                due = Instant::now() + INTERVAL;
                check(&handle, opened, &mut seen);
            }
        });
        if let Err(e) = spawned {
            log::error!("autosave thread did not start: {e}");
        }
        Self { enabled: AtomicBool::new(enabled), opened: Mutex::new(tx) }
    }

    /// A project just opened (or the engine rebooted): take a new baseline.
    pub fn project_opened(&self) {
        if let Ok(tx) = self.opened.lock() {
            let _ = tx.send(());
        }
    }
}

/// One wake-up. `opened` re-baselines: what's on disk now is what the operator
/// came back to, so it doesn't count as a change to snapshot.
fn check(app: &AppHandle, opened: bool, seen: &mut Option<u64>) {
    let state = app.state::<AppState>();
    let session = state.session();
    if opened {
        *seen = None;
    }
    if !session.engine.as_ref().is_some_and(|e| e.status().running) {
        return;
    }
    let t0 = Instant::now();
    let snap = match collect(&session.scene_path, live_scene(&session)) {
        Ok(s) => s,
        Err(e) => return log::debug!("autosave skipped: {e}"),
    };
    let print = fingerprint(&snap);
    let baseline = seen.is_none();
    let changed = seen.is_some_and(|prev| prev != print);
    *seen = Some(print);
    let path = session.scene_dir().join(SNAPSHOT);
    if !app.state::<Autosave>().enabled.load(Ordering::Relaxed) || !(changed || (baseline && !path.exists())) {
        return;
    }
    match save(&path, &snap) {
        Ok(bytes) => log::info!("autosaved {} ({} kB, {} ms)", path.display(), bytes / 1024, t0.elapsed().as_millis()),
        Err(e) => log::warn!("autosave failed: {e}"),
    }
}

/// Below the render and UI threads (macOS); elsewhere the default priority.
fn lower_priority() {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_UTILITY: u32 = 0x11;
        // SAFETY: changes only the calling thread's QoS; takes no pointers.
        unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
    }
}

/// `{enabled, saved_ms}`: from the file's metadata, so the menu reads nothing
/// but a stat.
#[tauri::command]
pub fn autosave_status(autosave: State<Autosave>, state: State<AppState>) -> Value {
    let saved_ms = files::mtime_ms(&state.session().scene_dir().join(SNAPSHOT));
    json!({ "enabled": autosave.enabled.load(Ordering::Relaxed), "saved_ms": saved_ms, "now_ms": files::now_ms() })
}

#[tauri::command]
pub fn autosave_set_enabled(app: AppHandle, autosave: State<Autosave>, enabled: bool) -> Result<(), String> {
    autosave.enabled.store(enabled, Ordering::Relaxed);
    let mut doc = projects::read_settings(&app);
    doc[SETTING] = json!(enabled);
    projects::write_settings(&app, &doc)
}

/// Replace the open show with its snapshot and reboot the engine on it. Main
/// thread (like every project open).
#[tauri::command]
pub fn autosave_restore(app: AppHandle, state: State<AppState>) -> Result<Value, String> {
    let session = state.session();
    let scene_path = session.scene_path.clone();
    let dir = session.scene_dir();
    let snap = read_snapshot(&dir.join(SNAPSHOT))?;
    match collect(&scene_path, live_scene(&session)) {
        Ok(current) => save(&dir.join(BEFORE_RESTORE), &current).map(|_| ())?,
        // A broken scene is usually why you're restoring: nothing worth keeping.
        Err(e) => log::warn!("restore: current state not kept: {e}"),
    }
    drop(session);
    let mut applied = Ok(());
    let info = projects::open_with(&app, &state, scene_path.clone(), || applied = apply(&snap, &scene_path));
    applied?;
    log::info!("restored autosave into {}", dir.display());
    info
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn put(dir: &Path, rel: &str, text: &str) {
        let p = dir.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    fn get(dir: &Path, rel: &str) -> String {
        std::fs::read_to_string(dir.join(rel)).unwrap()
    }

    fn show(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("wzrd-autosave-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        put(&dir, "scene.json", r#"{"v":"file"}"#);
        put(&dir, DRAFT, r#"{"v":"design"}"#);
        put(&dir, "session.json", r#"{"v":1}"#);
        put(&dir, "effects/glow/shader.wgsl", "// v1");
        put(&dir, "effects/glow/descriptor.json", r#"{"v":1}"#);
        put(&dir, "packs/p/identity.json", r#"{"v":1}"#);
        dir
    }

    /// The whole promise: break the show, restore, get the snapshot back with
    /// the live scene booting live and the design scene booting into design.
    #[test]
    fn restore_brings_the_show_back_and_keeps_newer_files() {
        let dir = show("restore");
        let scene = dir.join("scene.json");
        let snap = collect(&scene, Some(r#"{"v":"live"}"#.into())).unwrap();
        assert!(!snap.files.keys().any(|k| k.starts_with(EFFECTS)), "the shared library plays, not the show's copy");
        save(&dir.join(SNAPSHOT), &snap).unwrap();

        put(&dir, "scene.json", "{ broken");
        put(&dir, DRAFT, r#"{"v":"later"}"#);
        put(&dir, "session.json", r#"{"v":2}"#);
        put(&dir, "effects/glow/shader.wgsl", "// v2");
        put(&dir, "packs/new/identity.json", r#"{"v":1}"#);

        apply(&read_snapshot(&dir.join(SNAPSHOT)).unwrap(), &scene).unwrap();

        assert_eq!(get(&dir, "scene.json"), r#"{"v":"live"}"#);
        assert_eq!(get(&dir, DRAFT), r#"{"v":"design"}"#);
        assert_eq!(get(&dir, "session.json"), r#"{"v":1}"#);
        assert_eq!(get(&dir, "effects/glow/shader.wgsl"), "// v2", "not in the snapshot, so untouched");
        assert_eq!(get(&dir, "packs/p/identity.json"), r#"{"v":1}"#);
        assert!(dir.join("packs/new/identity.json").is_file(), "a restore never deletes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A show that plays its own `effects/` (`.local`) keeps them in the snapshot.
    /// A snapshot from before effects were left out still restores everything
    /// else, and writes its effects back only into such a show.
    #[test]
    fn effects_ride_along_only_where_the_show_plays_them() {
        let dir = show("local-fx");
        let scene = dir.join("scene.json");
        put(&dir, "effects/.local", "");
        let snap = collect(&scene, None).unwrap();
        assert_eq!(snap.files.get("effects/glow/shader.wgsl").map(String::as_str), Some("// v1"));
        put(&dir, "effects/glow/shader.wgsl", "// v2");
        apply(&snap, &scene).unwrap();
        assert_eq!(get(&dir, "effects/glow/shader.wgsl"), "// v1");
        let _ = std::fs::remove_dir_all(&dir);

        let dir = show("old-snapshot");
        let scene = dir.join("scene.json");
        let mut files = BTreeMap::new();
        files.insert("effects/glow/shader.wgsl".to_string(), "// old".to_string());
        files.insert("effects/gone/shader.wgsl".to_string(), "// old".to_string());
        files.insert("session.json".to_string(), r#"{"v":0}"#.to_string());
        let old = Snapshot { live: "{}".into(), design: "{}".into(), files };
        apply(&old, &scene).unwrap();
        assert_eq!(get(&dir, "session.json"), r#"{"v":0}"#);
        assert_eq!(get(&dir, "effects/glow/shader.wgsl"), "// v1");
        assert!(!dir.join("effects/gone").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A show caught mid-write must not replace a good snapshot.
    #[test]
    fn a_broken_scene_refuses_and_a_broken_file_stays_out() {
        let dir = show("broken");
        let scene = dir.join("scene.json");
        put(&dir, "session.json", r#"{"v":"#);
        let snap = collect(&scene, None).unwrap();
        assert!(!snap.files.contains_key("session.json"));
        assert_eq!(snap.live, r#"{"v":"file"}"#, "no engine: live is what a reboot brings up");

        put(&dir, DRAFT, "{ broken");
        assert!(collect(&scene, None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_snapshot_cannot_write_outside_the_show() {
        let dir = show("escape");
        let mut files = BTreeMap::new();
        files.insert("../escaped.json".to_string(), "{}".to_string());
        let snap = Snapshot { live: "{}".into(), design: "{}".into(), files };
        assert!(apply(&snap, &dir.join("scene.json")).is_err());
        assert!(!dir.parent().unwrap().join("escaped.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
