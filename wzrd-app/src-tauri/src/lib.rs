//! WZRD Tauri shell — single-process host for the `render-core` engine
//! (app-collapse Step 2).
//!
//! The shell runs the engine as a library on an in-process render thread:
//! one process, two windows (webview + engine output). Tauri commands call
//! `rpc::dispatch` directly — the same §3.11 surface the engine's WS server
//! (still alive on 127.0.0.1:9123) serves to external MCP / remote clients.
//! The headless agent path (`render-core --scene foo.json`, winit-hosted)
//! is unchanged and lives in the separate `render-core` binary.
//!
//! A1 (gig plan D13): the engine re-roots in-process — `projects.rs` swaps
//! the current `Session` (engine + scene path) on a project switch or an
//! "engine restart"; the windows outlive every engine.

mod applog;
mod audio;
mod autosave;
mod decks;
mod effects_home;
#[cfg(debug_assertions)]
mod devport;
mod engine;
mod files;
mod fork;
mod hub;
mod layout;
mod led;
mod library;
mod midi;
mod midi_relay;
mod output;
mod projects;
mod rig;
mod recovery;
mod relink;
mod rpc;
mod stallwatch;
#[cfg(target_os = "macos")]
mod underlay;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use tauri::Manager;

use crate::engine::{EngineHandle, EngineWindows};

/// The bus the tee logger forwards to. `render_core::telemetry::global_bus`
/// is a set-once global — it would keep pointing at the first engine's bus
/// after a project switch — so the shell keeps its own, re-pointed by every
/// engine boot.
static LOG_BUS: Mutex<Option<render_core::telemetry::Bus>> = Mutex::new(None);

pub(crate) fn set_log_bus(bus: &render_core::telemetry::Bus) {
    *LOG_BUS.lock().expect("log bus lock") = Some(bus.clone());
}

/// Info and louder, except the GPU stack's chatter below Warn: wgpu-core logs
/// "Device::maintain: waiting for submission index N" at INFO on every
/// maintain (~180/s), so `RUST_LOG=info` would flood the Debug log. stderr
/// still gets whatever `RUST_LOG` asks for. (Twin of render-core's main.rs.)
fn forward_to_bus(record: &log::Record) -> bool {
    let gpu_stack = ["wgpu_core", "wgpu_hal", "naga"]
        .iter()
        .any(|p| record.target().starts_with(p));
    record.level() <= if gpu_stack { log::Level::Warn } else { log::Level::Info }
}

/// Tee logger: stderr via env_logger + the engine's `log` telemetry channel
/// once the bus exists (Core::new sets the global). Same shape as the
/// standalone binary's logger — the webview's Debug log stream depends on
/// it. Only Info and louder are forwarded (GPU stack: Warn and louder); the
/// bus internals log at trace, which also breaks any recursion.
struct TeeLogger {
    inner: env_logger::Logger,
    /// `~/WZRD/logs/wzrd-<date>.log` (`applog.rs`): what the bus gets, kept.
    file: Option<applog::LogFile>,
}

impl log::Log for TeeLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        self.inner.enabled(metadata)
    }

    fn log(&self, record: &log::Record) {
        self.inner.log(record);
        if forward_to_bus(record) && self.inner.matches(record) {
            let message = record.args().to_string();
            if let Some(file) = &self.file {
                file.line(record.level().as_str(), record.target(), &message);
            }
            // Clone out of the lock: emit_log logs at trace internally.
            let bus = LOG_BUS.lock().ok().and_then(|b| b.clone());
            if let Some(bus) = bus {
                bus.emit_log(
                    record.level().as_str().to_ascii_lowercase().as_str(),
                    record.target(),
                    &message,
                );
            }
        }
    }

    fn flush(&self) {
        self.inner.flush();
    }
}

pub struct AppState {
    /// Engine + preview windows — outlive every engine instance.
    pub windows: Arc<EngineWindows>,
    /// The open project. Swapped whole by `projects::open`; readers clone
    /// the `Arc` and never hold the lock across an engine call.
    session: RwLock<Arc<Session>>,
    /// Serialises project switches / restarts.
    pub switching: Mutex<()>,
    /// Audio feature server child, when this app started it (`audio.rs`).
    /// Killed alongside the engine on window close.
    pub audio_child: Mutex<Option<std::process::Child>>,
}

/// One engine instance on one scene path. `engine` is `None` when the boot
/// failed (bad scene, missing pack) — the shell stays up so the operator
/// can pick another project or retry.
pub struct Session {
    pub engine: Option<Arc<EngineHandle>>,
    pub scene_path: PathBuf,
    /// Where this show's effects live (`effects_home::dir_for`).
    pub effects_dir: PathBuf,
    /// Lazily-resolved pack directory (from `pack.info`), cached so mask
    /// loads don't pay an RPC round trip each.
    pub pack_dir: OnceLock<PathBuf>,
    /// Why `engine` is `None`.
    pub boot_error: Option<String>,
}

impl Session {
    pub fn new(scene_path: PathBuf, engine: Result<EngineHandle, String>) -> Self {
        let effects_dir = effects_home::dir_for(&scene_path);
        let (engine, boot_error) = match engine {
            Ok(e) => (Some(Arc::new(e)), None),
            Err(e) => (None, Some(e)),
        };
        Self {
            engine,
            scene_path,
            effects_dir,
            pack_dir: OnceLock::new(),
            boot_error,
        }
    }

    pub fn scene_dir(&self) -> PathBuf {
        self.scene_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }
}

impl AppState {
    pub fn session(&self) -> Arc<Session> {
        Arc::clone(&self.session.read().expect("session lock"))
    }

    pub fn set_session(&self, s: Session) {
        *self.session.write().expect("session lock") = Arc::new(s);
    }

    /// The running engine, or the reason there is none.
    pub fn engine(&self) -> Result<Arc<EngineHandle>, String> {
        let s = self.session();
        s.engine.clone().ok_or_else(|| {
            s.boot_error
                .clone()
                .unwrap_or_else(|| "engine not running".to_string())
        })
    }

    /// One §3.11 request to the running engine, its error as the webview's
    /// string.
    pub fn request(
        &self,
        method: &str,
        params: serde_json::Value,
        timeout: std::time::Duration,
    ) -> Result<serde_json::Value, String> {
        self.engine()?.request(method, params, timeout).map_err(|e| format!("{e:#}"))
    }
}

/// Run blocking work (disk, SQLite, a child process, the hub) off the main
/// thread and the async runtime: the body of every async command that does I/O.
pub(crate) async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| e.to_string())?
}

/// Run `f` on the main thread (window work, an engine boot's surface attach)
/// and wait for its result. Only from a thread that isn't the main one (a
/// `blocking` body): from the main thread it would wait on itself.
pub(crate) fn on_main<T: Send + 'static>(
    app: &tauri::AppHandle,
    f: impl FnOnce(&tauri::AppHandle) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    let (tx, rx) = crossbeam_channel::bounded(1);
    let a = app.clone();
    app.run_on_main_thread(move || {
        let _ = tx.send(f(&a));
    })
    .map_err(|e| format!("main thread unavailable: {e}"))?;
    rx.recv().map_err(|_| "the main thread dropped the call".to_string())?
}

/// Resolve `--scene` from process args or env var `WZRD_SCENE`; `None` when
/// neither is given (boot then opens the last show, else the example show).
///
/// Relative paths are tried first against the current CWD (matches a normal
/// shell invocation) and then against the `wzrd-app/` directory — that lets
/// `cargo tauri dev` work with paths like `../render-core/examples/foo.json`
/// even though cargo silently switches CWD to `wzrd-app/src-tauri/` before
/// launching the binary.
fn resolve_scene_path() -> Result<Option<PathBuf>, String> {
    let raw = if let Ok(p) = std::env::var("WZRD_SCENE") {
        Some(p)
    } else {
        let mut args = std::env::args().skip(1);
        let mut found = None;
        while let Some(a) = args.next() {
            if a == "--scene" {
                if let Some(v) = args.next() {
                    found = Some(v);
                }
            }
        }
        found
    };
    let Some(raw) = raw else { return Ok(None) };
    let p = PathBuf::from(&raw);
    if p.is_absolute() {
        return Ok(Some(p));
    }
    if p.exists() {
        return Ok(Some(p));
    }
    // Fallback: interpret relative to the wzrd-app/ root (the parent of the
    // src-tauri manifest dir). Lets users type paths the way they would from
    // the project root regardless of cargo's CWD games.
    let manifest_parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf);
    if let Some(parent) = manifest_parent {
        let candidate = parent.join(&p);
        if candidate.exists() {
            return Ok(Some(candidate));
        }
    }
    Err(format!(
        "scene path {raw:?} not found (tried CWD {} and the wzrd-app/ root)",
        std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "<unknown>".into())
    ))
}

/// The shell starts the audio feature server at boot (no page) unless
/// `WZRD_AUDIO=0` (or `false` / `off` / `no`) opts out.
fn audio_autostart() -> bool {
    !matches!(
        std::env::var("WZRD_AUDIO").ok().as_deref(),
        Some("0") | Some("false") | Some("off") | Some("no")
    )
}

/// Full teardown, callable from any exit path: stop + join the render
/// thread (Core persists the session and drops the GPU context on that
/// thread), then kill the audio child. Idempotent.
fn shutdown_all(state: &AppState) {
    if let Some(engine) = state.session().engine.as_ref() {
        engine.shutdown();
    }
    if let Ok(mut guard) = state.audio_child.lock() {
        if let Some(mut c) = guard.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// The desk's timers (row auto-play, throttled writes, the hub wire) keep their
/// rate while another app covers the window. WebKit counts a covered page as
/// hidden and slows it three ways: it suspends the page's process
/// (`backgroundThrottling` in tauri.conf.json turns that off), holds timers to one
/// tick a second, and lets App Nap stall the process for seconds. Only private
/// preferences stop the last two; without them auto-play misses short loops.
#[cfg(target_os = "macos")]
fn keep_covered_page_running(app: &tauri::AppHandle) {
    use objc2::runtime::{AnyObject, Bool};
    use objc2::{msg_send, sel};
    let Some(main) = app.get_webview_window("main") else { return };
    let set = main.with_webview(|webview| unsafe {
        let view: *mut AnyObject = webview.inner().cast();
        let config: *mut AnyObject = msg_send![view, configuration];
        let prefs: *mut AnyObject = msg_send![config, preferences];
        let timers: Bool = msg_send![prefs, respondsToSelector: sel!(_setHiddenPageDOMTimerThrottlingEnabled:)];
        let nap: Bool = msg_send![prefs, respondsToSelector: sel!(_setPageVisibilityBasedProcessSuppressionEnabled:)];
        if !timers.as_bool() || !nap.as_bool() {
            log::warn!("this WebKit can't keep a covered desk at full rate: don't cover its window during a show");
            return;
        }
        let _: () = msg_send![prefs, _setHiddenPageDOMTimerThrottlingEnabled: Bool::NO];
        let _: () = msg_send![prefs, _setPageVisibilityBasedProcessSuppressionEnabled: Bool::NO];
    });
    if let Err(e) = set {
        log::warn!("covered desk: {e}");
    }
}

pub fn run() {
    let inner = env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"),
    )
    .build();
    log::set_max_level(inner.filter());
    let file = applog::LogFile::open();
    let file_path = file.as_ref().map(|f| f.path().to_path_buf());
    log::set_boxed_logger(Box::new(TeeLogger { inner, file })).expect("logger already set");
    // Panics on any thread (render, decoders, workers) land in the log file
    // with a backtrace; they used to reach only stderr.
    applog::install_panic_hook();
    if let Some(path) = file_path {
        log::info!("logging to {}", path.display());
    }

    // The engine render thread now lives in this process — hold the same
    // App Nap / timer-coalescing opt-out the standalone binary takes, or
    // the frame rate collapses to ~9 fps when the app loses focus (§3.1b).
    #[cfg(target_os = "macos")]
    render_core::hold_latency_critical_assertion();

    let builder = tauri::Builder::default();
    // WebKit ends the page's process under memory pressure or on a crash of its
    // own, which leaves a blank desk and no auto-play until someone reloads it.
    #[cfg(target_os = "macos")]
    let builder = builder.on_web_content_process_terminate(|webview| {
        log::error!("the desk's web process ended — reloading {:?}", webview.label());
        if let Err(e) = webview.reload() {
            log::error!("reloading the desk: {e}");
        }
    });
    builder
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            // Scene: `WZRD_SCENE` / `--scene`, else the most recently opened
            // project from settings.json (a Finder launch has no env), else
            // (first run) the example show.
            let scene_path = match resolve_scene_path() {
                Ok(Some(p)) => Some(p),
                Ok(None) => projects::last_opened(app.handle())
                    .or_else(|| projects::example_show(app.handle())),
                Err(e) => {
                    log::error!("{e}");
                    return Err(e.into());
                }
            };
            let scene_path = scene_path.map(|p| p.canonicalize().unwrap_or(p));

            app.manage(output::Output::new(app.handle()));
            let windows = EngineWindows::create(app.handle()).map_err(|e| {
                log::error!("could not create engine windows: {e:#}");
                e.to_string()
            })?;
            app.manage(AppState {
                windows,
                session: RwLock::new(Arc::new(Session::new(
                    scene_path.clone().unwrap_or_default(),
                    Err("no project open — pick one from the project menu".into()),
                ))),
                switching: Mutex::new(()),
                audio_child: Mutex::new(None),
            });
            let autosave = autosave::Autosave::start(app.handle());
            app.manage(autosave);

            // A failed boot keeps the shell up (engine down + the reason),
            // so the operator can pick another project instead of facing a
            // dead app.
            if let Some(scene_path) = scene_path {
                log::info!("scene={} (engine in-process)", scene_path.display());
                if let Err(e) = projects::open(app.handle(), &app.state::<AppState>(), scene_path) {
                    log::error!("could not start in-process engine: {e}");
                }
            } else {
                log::warn!("no scene bound (WZRD_SCENE / --scene / recent project) — starting without an engine");
            }

            #[cfg(target_os = "macos")]
            keep_covered_page_running(app.handle());

            // Output starts off; scripted launches may turn it on.
            output::guard_operator_window(app.handle());
            output::apply_env(app.handle());
            output::spawn_watcher(app.handle().clone());
            stallwatch::spawn_watchdog(app.handle().clone());

            let audio_server = audio::AudioServer::new(app.handle());
            if audio_autostart() {
                // Non-fatal and off the main thread: it may build first, and
                // the shell is fully usable without audio. No page: only the
                // lamp's click opens it.
                let (audio_server, handle) = (Arc::clone(&audio_server), app.handle().clone());
                let _ = std::thread::Builder::new()
                    .name("audio-server-start".into())
                    .spawn(move || {
                        audio_server.ensure(&handle, false);
                        audio_server.keep_running(&handle);
                    });
            }
            app.manage(audio_server);

            // Studio plan A1: attach to (or spawn) the hub off the main
            // thread, then keep its lamp current; scope media URLs.
            let hub = hub::Hub::new();
            hub.spawn_monitor(app.handle().clone());
            app.manage(hub);
            app.manage(midi::Midi::start(app.handle()));
            library::allow_scope(app.handle());

            #[cfg(debug_assertions)]
            devport::spawn(app.handle().clone());
            Ok(())
        })
        .invoke_handler(stallwatch::timed(tauri::generate_handler![
            rpc::engine_status,
            rpc::pack_info,
            rpc::identity_set,
            rpc::scene_get_state,
            rpc::scene_load,
            rpc::param_set,
            rpc::param_override,
            rpc::live_set_param,
            rpc::live_load,
            rpc::master_set,
            rpc::effect_describe,
            rpc::session_save,
            rpc::promote,
            rpc::pull,
            rpc::preview_set_source,
            rpc::preview_file,
            rpc::preview_seek,
            rpc::probe_get_thresholds,
            rpc::probe_set_thresholds,
            rpc::alignment_get,
            rpc::alignment_set,
            rpc::alignment_reset,
            rpc::alignment_set_test_pattern,
            rpc::wgsl_validate,
            rpc::perf_ui_report,
            stallwatch::ui_stall_report,
            stallwatch::ui_stall_enabled,
            stallwatch::ui_freeze_mark,
            rpc::effect_upsert,
            rpc::effect_remove,
            rpc::effect_thumbnail,
            decks::tile_thumbnail,
            decks::tile_thumbs,
            rpc::effect_thumbs,
            rpc::effect_library_read,
            rpc::effect_agent_groups_read,
            rpc::effect_library_write,
            rpc::last_payload,
            rpc::preview_set_slot,
            rpc::preview_mode,
            rpc::telemetry_demand,
            rpc::list_effects,
            rpc::read_effect,
            rpc::read_scene_file,
            rpc::write_scene_file,
            rpc::read_mask_png,
            rpc::transport_set,
            rpc::clip_transport,
            rpc::sound_clips,
            rpc::layer_clear_memory,
            rpc::param_list,
            projects::projects_list,
            projects::project_current,
            projects::project_open,
            projects::engine_restart,
            projects::project_delete,
            fork::project_save_as,
            autosave::autosave_status,
            autosave::autosave_set_enabled,
            autosave::autosave_restore,
            relink::relink_missing,
            output::output_displays,
            output::output_state,
            output::output_set,
            output::output_options,
            output::operator_fullscreen_toggle,
            output::output_identify,
            layout::ui_layout_read,
            layout::ui_layout_write,
            led::led_get,
            led::led_set,
            rig::rig_check,
            rig::rig_fix,
            midi::midi_ports,
            midi::midi_send,
            midi::midi_templates,
            midi::midi_config_read,
            midi::midi_config_write,
            midi_relay::midi_relay,
            midi_relay::midi_relay_target,
            midi_relay::midi_relay_target_set,
            audio::audio_server_status,
            audio::audio_server_start,
            audio::audio_server_link,
            hub::hub_status,
            hub::hub_ensure,
            hub::hub_restart,
            hub::hub_call,
            library::library_dir,
            library::library_roots,
            library::library_names,
            library::library_record,
            library::library_tags,
            library::library_items,
            library::library_open,
            decks::decks_read,
            decks::decks_write,
            decks::deck_place,
            decks::deck_slots,
        ]))
        .on_window_event(|window, event| {
            // The engine window has its own handler (engine.rs); closing the
            // operator (webview) window quits the app — teardown is
            // centralized in the ExitRequested handler below.
            if window.label() != "main" {
                return;
            }
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                window.app_handle().exit(0);
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building WZRD Tauri shell")
        .run(|app, event| {
            if let tauri::RunEvent::ExitRequested { .. } = event {
                // Joins the render thread *before* tauri destroys windows —
                // Core's surface (and its window handle) drop while the
                // native window is still alive (spike a: clean teardown).
                if let Some(state) = app.try_state::<AppState>() {
                    shutdown_all(&state);
                }
            }
        });
}
