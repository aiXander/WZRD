//! The audio feature server (`Realtime_PyAudio_FFT`, a separate repo): the
//! TopBar Audio lamp's click, and `WZRD_AUDIO=1` / `--audio` at boot.
//!
//! `ensure`: find the checkout → already answering? just open its page →
//! otherwise build + run the Rust binary (`make start-rust`, minus its
//! `--open`), turn its FFT off, open its page in a new browser window. The
//! server sends OSC to the engine's :9000 by itself, so nothing else connects
//! them: the lamp goes green when packets arrive.
//!
//! The checkout: `WZRD_AUDIO_DIR` → `audio_server_dir` in the per-machine
//! `settings.json` (set by "Choose folder…" in the lamp's popover) → a repo
//! of that name next to this one or in the usual code folders.
//!
//! The child is ours: `shutdown_all` kills it with the app. A server started
//! by hand is only attached to; its FFT setting is left alone.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Manager, State};

use crate::{hub, projects, AppState};

const REPO_NAME: &str = "Realtime_PyAudio_FFT";
const SETTINGS_KEY: &str = "audio_server_dir";
/// `configs/main.yaml` → open the input device → bind.
const SPAWN_WAIT: Duration = Duration::from_secs(20);
const PROBE_TIMEOUT: Duration = Duration::from_millis(800);

#[derive(Debug, Clone, Serialize)]
pub struct AudioServerStatus {
    /// `idle` · `missing` (no checkout) · `building` · `starting` · `running` · `failed`.
    pub state: &'static str,
    pub error: Option<String>,
    /// The settings file a linked folder is saved to (shown in the popover).
    pub settings_path: Option<String>,
}

pub struct AudioServer {
    status: Mutex<AudioServerStatus>,
    /// Serialises starts: a second click while one runs is a no-op.
    starting: Mutex<()>,
}

impl AudioServer {
    pub fn new(app: &AppHandle) -> Arc<Self> {
        Arc::new(Self {
            status: Mutex::new(AudioServerStatus {
                state: "idle",
                error: None,
                settings_path: projects::settings_path(app).map(|p| p.to_string_lossy().into_owned()),
            }),
            starting: Mutex::new(()),
        })
    }

    pub fn status(&self) -> AudioServerStatus {
        self.status.lock().expect("audio status lock").clone()
    }

    fn set(&self, state: &'static str, error: Option<String>) {
        if let Some(e) = &error {
            log::error!("audio server: {e}");
        }
        let mut s = self.status.lock().expect("audio status lock");
        s.state = state;
        s.error = error;
    }

    /// Blocking (a first build takes minutes) — call off the main thread.
    pub fn ensure(&self, app: &AppHandle) -> AudioServerStatus {
        let Ok(_guard) = self.starting.try_lock() else {
            return self.status();
        };
        self.set("starting", None);
        let Some(dir) = find_checkout(app) else {
            self.set("missing", None);
            return self.status();
        };
        let cfg = ServerConfig::read(&dir);
        if !cfg.answers() {
            if let Err(e) = self.launch(app, &dir, &cfg) {
                self.set("failed", Some(e));
                return self.status();
            }
            cfg.turn_fft_off();
        }
        open_browser_window(&cfg.url());
        self.set("running", None);
        self.status()
    }

    /// Build + spawn + wait for its page to answer. A child that outlived an
    /// earlier failed wait is waited on again, not doubled.
    fn launch(&self, app: &AppHandle, dir: &Path, cfg: &ServerConfig) -> Result<(), String> {
        let state = app.state::<AppState>();
        let log_path = hub::wzrd_dir().join("audio-server.log");
        let alive = state
            .audio_child
            .lock()
            .expect("audio lock")
            .as_mut()
            .is_some_and(|c| matches!(c.try_wait(), Ok(None)));
        if !alive {
            self.set("building", None);
            let log = open_log(&log_path)?;
            let binary = build(dir, &log, &log_path)?;
            self.set("starting", None);
            let child = Command::new(&binary)
                .current_dir(dir)
                .stdin(Stdio::null())
                .stdout(log.try_clone().map_err(|e| e.to_string())?)
                .stderr(log)
                .spawn()
                .map_err(|e| format!("running {}: {e}", binary.display()))?;
            log::info!("audio server: spawned pid {} (log {})", child.id(), log_path.display());
            *state.audio_child.lock().expect("audio lock") = Some(child);
        }
        let deadline = Instant::now() + SPAWN_WAIT;
        loop {
            if cfg.answers() {
                return Ok(());
            }
            let exited = state
                .audio_child
                .lock()
                .expect("audio lock")
                .as_mut()
                .is_none_or(|c| !matches!(c.try_wait(), Ok(None)));
            if exited {
                return Err(format!("It exited during startup:\n{}", log_tail(&log_path)));
            }
            if Instant::now() > deadline {
                return Err(format!(
                    "No answer on port {} after {} s — see {}",
                    cfg.http_port,
                    SPAWN_WAIT.as_secs(),
                    log_path.display()
                ));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
}

// ---------------------------------------------------------------------------
// Finding the checkout
// ---------------------------------------------------------------------------

fn is_checkout(dir: &Path) -> bool {
    dir.join("engine/server/Cargo.toml").is_file()
}

fn find_checkout(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("WZRD_AUDIO_DIR") {
        return Some(hub::expand_home(&p)).filter(|d| is_checkout(d));
    }
    let linked = projects::read_settings(app)
        .get(SETTINGS_KEY)
        .and_then(Value::as_str)
        .map(PathBuf::from);
    linked.into_iter().chain(default_locations()).find(|d| is_checkout(d))
}

/// Next to this repo (any ancestor), then the usual code folders.
fn default_locations() -> Vec<PathBuf> {
    let home = hub::home();
    let repo = hub::repo_dir();
    repo.ancestors()
        .skip(1)
        .take_while(|a| *a != home && a.starts_with(&home))
        .map(Path::to_path_buf)
        .chain(
            ["Documents/GitHub", "GitHub", "Developer", "code", "dev", "src", "projects", ""]
                .iter()
                .map(|d| home.join(d)),
        )
        .map(|d| d.join(REPO_NAME))
        .collect()
}

/// Remember the checkout on this machine (`settings.json`).
#[tauri::command]
pub fn audio_server_link(app: AppHandle, path: String) -> Result<(), String> {
    link(&app, &path)
}

pub fn link(app: &AppHandle, path: &str) -> Result<(), String> {
    let dir = hub::expand_home(path.trim());
    if !is_checkout(&dir) {
        return Err(format!(
            "{} has no engine/server/Cargo.toml. Pick the {REPO_NAME} folder itself, on its `rust-engine` branch \
             (the default branch has no Rust engine yet)",
            dir.display()
        ));
    }
    let dir = dir.canonicalize().unwrap_or(dir);
    let mut doc = projects::read_settings(app);
    doc[SETTINGS_KEY] = json!(dir.to_string_lossy());
    projects::write_settings(app, &doc)
}

// ---------------------------------------------------------------------------
// Building and logging
// ---------------------------------------------------------------------------

/// Absolute `cargo` (a Finder-launched app has no shell `PATH`). rustup's
/// first: Homebrew's ignores the repo's `rust-toolchain.toml`.
fn cargo_path() -> PathBuf {
    [
        hub::home().join(".cargo/bin/cargo"),
        PathBuf::from("/opt/homebrew/bin/cargo"),
        PathBuf::from("/usr/local/bin/cargo"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .unwrap_or_else(|| PathBuf::from("cargo"))
}

/// `cargo build --release -p server` (under a second when nothing changed).
/// A failed rebuild still runs the binary already there (no network for the
/// pinned toolchain, say); only a checkout that never built is an error.
fn build(dir: &Path, log: &std::fs::File, log_path: &Path) -> Result<PathBuf, String> {
    let binary = dir.join("engine/target/release/audio-server");
    let mut cmd = Command::new(cargo_path());
    cmd.args(["build", "--release", "-p", "server"])
        .current_dir(dir.join("engine"))
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log.try_clone().map_err(|e| e.to_string())?);
    // Under `pnpm tauri dev` this process inherits cargo's own environment,
    // which would override the audio repo's toolchain pin and target dir.
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("CARGO") || k == "RUSTUP_TOOLCHAIN" {
            cmd.env_remove(k);
        }
    }
    let why = match cmd.status() {
        Ok(s) if s.success() => return Ok(binary),
        Ok(_) => format!("Building it failed:\n{}", log_tail(log_path)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            "Building it needs Rust, which isn't installed (https://rustup.rs)".to_string()
        }
        Err(e) => format!("running cargo: {e}"),
    };
    if binary.is_file() {
        log::warn!("audio server: {why} — running the existing binary");
        Ok(binary)
    } else {
        Err(why)
    }
}

/// A fresh log per launch, next to `hub.log`.
fn open_log(path: &Path) -> Result<std::fs::File, String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    }
    std::fs::File::create(path).map_err(|e| format!("opening {}: {e}", path.display()))
}

fn log_tail(path: &Path) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty() && !l.contains(" INFO ")).collect();
    lines[lines.len().saturating_sub(4)..].join("\n")
}

// ---------------------------------------------------------------------------
// Talking to the server
// ---------------------------------------------------------------------------

struct ServerConfig {
    host: String,
    ws_port: u16,
    http_port: u16,
}

impl ServerConfig {
    /// The `ws:` block of the config the binary will load: main.yaml, else the
    /// example it gets seeded from. The ports vary per machine (this one had
    /// to move off 8765). A line scan: the block is flat, no YAML dependency.
    fn read(dir: &Path) -> Self {
        let text = ["configs/main.yaml", "configs/main.example.yaml"]
            .iter()
            .find_map(|f| std::fs::read_to_string(dir.join(f)).ok())
            .unwrap_or_default();
        Self::parse(&text)
    }

    fn parse(yaml: &str) -> Self {
        let mut cfg = Self { host: "127.0.0.1".into(), ws_port: 8765, http_port: 8766 };
        let mut in_ws = false;
        for line in yaml.lines() {
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            if !line.starts_with(' ') {
                in_ws = line.trim_end() == "ws:";
            } else if let (true, Some((key, value))) = (in_ws, line.split_once(':')) {
                let value = value.trim().trim_matches(['"', '\'']);
                match key.trim() {
                    "host" if value != "0.0.0.0" => cfg.host = value.to_string(),
                    "port" => cfg.ws_port = value.parse().unwrap_or(cfg.ws_port),
                    "http_port" => cfg.http_port = value.parse().unwrap_or(cfg.http_port),
                    _ => {}
                }
            }
        }
        cfg
    }

    /// Same URL as the server's own `--open`.
    fn url(&self) -> String {
        let query = if self.ws_port == 8765 { String::new() } else { format!("?ws_port={}", self.ws_port) };
        format!("http://{}:{}/index.html{query}", self.host, self.http_port)
    }

    /// Is the audio server's page on its port? Checks the page, so something
    /// else on the port isn't mistaken for it (the spawn then fails on the
    /// bind and says so).
    fn answers(&self) -> bool {
        let Some(addr) = (self.host.as_str(), self.http_port).to_socket_addrs().ok().and_then(|mut a| a.next()) else {
            return false;
        };
        let Ok(mut stream) = TcpStream::connect_timeout(&addr, PROBE_TIMEOUT) else {
            return false;
        };
        stream.set_read_timeout(Some(PROBE_TIMEOUT)).ok();
        stream.set_write_timeout(Some(PROBE_TIMEOUT)).ok();
        let head = format!("GET /index.html HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", self.host);
        let mut reply = Vec::new();
        stream.write_all(head.as_bytes()).is_ok()
            && stream.read_to_end(&mut reply).is_ok()
            && String::from_utf8_lossy(&reply).contains("<title>Realtime Audio Server</title>")
    }

    /// What the page's FFT toggle sends; the server keeps it in its config.
    /// WZRD reads only the L/M/H bands, onsets and BPM, so the FFT is wasted
    /// CPU here. Non-fatal: the feed works either way.
    fn turn_fft_off(&self) {
        let result = tungstenite::connect(format!("ws://{}:{}/", self.host, self.ws_port))
            .map_err(|e| e.to_string())
            .and_then(|(mut ws, _)| {
                let msg = json!({ "type": "set_fft", "enabled": false }).to_string();
                ws.send(tungstenite::Message::Text(msg)).map_err(|e| e.to_string())?;
                ws.close(None).ok();
                Ok(())
            });
        if let Err(e) = result {
            log::warn!("audio server: could not turn its FFT off: {e}");
        }
    }
}

// ---------------------------------------------------------------------------
// A new browser window
// ---------------------------------------------------------------------------

/// A window rather than a tab, where the default browser can be told to; a
/// plain open (usually a tab) otherwise.
fn open_browser_window(url: &str) {
    if !open_new_window(url) {
        #[cfg(target_os = "macos")]
        let opener = "open";
        #[cfg(not(target_os = "macos"))]
        let opener = "xdg-open";
        if let Err(e) = Command::new(opener).arg(url).status() {
            log::warn!("audio server: could not open {url}: {e}");
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn open_new_window(_url: &str) -> bool {
    false
}

#[cfg(target_os = "macos")]
fn open_new_window(url: &str) -> bool {
    const TAKES_NEW_WINDOW_ARG: &[&str] = &[
        "com.google.chrome",
        "com.google.chrome.canary",
        "com.brave.browser",
        "com.microsoft.edgemac",
        "com.vivaldi.vivaldi",
        "org.chromium.chromium",
        "org.mozilla.firefox",
    ];
    let Some(browser) = default_browser() else { return false };
    let status = if TAKES_NEW_WINDOW_ARG.contains(&browser.as_str()) {
        Command::new("open").args(["-n", "-b", &browser, "--args", "--new-window", url]).status()
    } else if browser == "com.apple.safari" {
        let script = format!(
            "tell application \"Safari\"\nactivate\nmake new document with properties {{URL:\"{url}\"}}\nend tell"
        );
        Command::new("osascript").args(["-e", &script]).status()
    } else {
        return false;
    };
    status.is_ok_and(|s| s.success())
}

/// The bundle id handling `http`, lowercased. None when never chosen (Safari,
/// but a plain `open` covers that).
#[cfg(target_os = "macos")]
fn default_browser() -> Option<String> {
    let plist = hub::home().join("Library/Preferences/com.apple.LaunchServices/com.apple.launchservices.secure.plist");
    let out = Command::new("plutil")
        .args(["-extract", "LSHandlers", "json", "-o", "-"])
        .arg(plist)
        .output()
        .ok()?;
    let handlers: Value = serde_json::from_slice(&out.stdout).ok()?;
    handlers
        .as_array()?
        .iter()
        .find(|h| h.get("LSHandlerURLScheme").and_then(Value::as_str) == Some("http"))?
        .get("LSHandlerRoleAll")?
        .as_str()
        .map(str::to_ascii_lowercase)
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

#[tauri::command]
pub fn audio_server_status(audio: State<'_, Arc<AudioServer>>) -> AudioServerStatus {
    audio.status()
}

#[tauri::command]
pub async fn audio_server_start(
    app: AppHandle,
    audio: State<'_, Arc<AudioServer>>,
) -> Result<AudioServerStatus, String> {
    let audio = Arc::clone(&audio);
    tauri::async_runtime::spawn_blocking(move || audio.ensure(&app))
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_ws_block_only() {
        // osc's port and a persisted quoted host are the traps.
        let cfg = ServerConfig::parse(
            "osc:\n  destinations:\n  - host: 10.0.0.9\n    port: 9000\nws:\n  enabled: true\n  host: \"127.0.0.1\"\n  port: 8767\n  # note\n  http_port: 8770\nui:\n  port: 1\n",
        );
        assert_eq!((cfg.host.as_str(), cfg.ws_port, cfg.http_port), ("127.0.0.1", 8767, 8770));
        assert_eq!(cfg.url(), "http://127.0.0.1:8770/index.html?ws_port=8767");
    }

    #[test]
    fn defaults_match_the_server() {
        assert_eq!(ServerConfig::parse("").url(), "http://127.0.0.1:8766/index.html");
    }
}
