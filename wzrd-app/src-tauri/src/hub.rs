//! The WZRD hub (studio plan L4, package A1): the long-lived MCP server
//! process (`python -m wzrd_mcp`, streamable HTTP on `127.0.0.1:8787`) that
//! owns `library.db`, render jobs, the Studio selection and the spend cap.
//! The app and every Claude Code session talk to it; the app talks JSON on
//! `/api/*`.
//!
//! Lifecycle (L4, S12): the app **attaches** when `GET /api/hello` answers
//! as a WZRD hub, and otherwise **spawns** one — detached into its own
//! process group, so it outlives the app (in-flight renders finish; the hub
//! exits itself after 1 h idle). `hub.lock` (`{pid, port}`) guards against
//! a second copy: a lock whose pid is alive means a hub is still starting,
//! so we wait instead of spawning. A foreign answer on the port is a red
//! lamp ("port 8787 taken"), never a spawn. The spawn uses an absolute `uv`
//! path — a Finder-launched app has no shell `PATH`.
//!
//! A monitor thread re-checks `hello` every few seconds and emits
//! `hub:status` on every change; the TopBar lamp renders it. "Restart hub"
//! SIGTERMs the lock's pid and spawns a fresh one.
//!
//! App startup restarts a hub nothing is using (`hello`'s `usage`: no running
//! job, no in-flight call, no open MCP stream, no agent call in the last
//! `AGENT_RECENT`), so a `wzrd_mcp/` edit reaches the hub with an app restart.
//! A busy hub, or one too old to report `usage`, is attached as before.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::Value;
use tauri::{AppHandle, Emitter};

pub const HUB_PORT: u16 = 8787;
const HELLO_TIMEOUT: Duration = Duration::from_millis(800);
/// How long a fresh spawn may take to answer `hello` (uv sync + imports).
const SPAWN_WAIT: Duration = Duration::from_secs(45);
const MONITOR_EVERY: Duration = Duration::from_secs(3);
/// A hub that went away while the app runs (its 1 h idle exit when the app's
/// polls stalled — macOS throttles a hidden app overnight — or a crash) is
/// respawned, at most this often so a hub that dies at boot doesn't loop hot.
const RESPAWN_EVERY: Duration = Duration::from_secs(30);
/// An agent call this recent means a Claude session is working with the hub:
/// startup leaves it alone (Claude Code holds no stream open between calls).
const AGENT_RECENT: Duration = Duration::from_secs(60);

/// The lamp: what the TopBar shows, pushed as `hub:status`.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct HubStatus {
    /// `up` · `starting` · `down` · `foreign` (port taken by something else).
    pub state: &'static str,
    pub pid: Option<u32>,
    pub version: Option<String>,
    pub media_root: String,
    /// Why it is down / foreign / failed to spawn.
    pub error: Option<String>,
}

pub struct Hub {
    status: Mutex<HubStatus>,
    /// Serialises spawn / restart.
    spawning: Mutex<()>,
}

/// `~/WZRD/media` (`WZRD_MEDIA_ROOT` overrides) — L1. Must match the hub's
/// `library.media_root()`.
pub fn media_root() -> PathBuf {
    match std::env::var("WZRD_MEDIA_ROOT") {
        Ok(p) if !p.is_empty() => expand_home(&p),
        _ => home().join("WZRD").join("media"),
    }
}

pub fn wzrd_dir() -> PathBuf {
    media_root().join(".wzrd")
}

pub fn db_path() -> PathBuf {
    wzrd_dir().join("library.db")
}

pub fn home() -> PathBuf {
    std::env::var("HOME").map(PathBuf::from).unwrap_or_default()
}

pub fn expand_home(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => home().join(rest),
        None => PathBuf::from(p),
    }
}

/// The repo holding `wzrd_mcp` — `WZRD_REPO`, else this checkout (the app
/// is built from it; a bundled app would set the env var).
pub fn repo_dir() -> PathBuf {
    if let Ok(p) = std::env::var("WZRD_REPO") {
        return expand_home(&p);
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or(manifest)
}

/// Absolute `uv`: `WZRD_UV`, else the usual install spots, else bare `uv`
/// (works only when launched from a shell).
fn uv_path() -> PathBuf {
    if let Ok(p) = std::env::var("WZRD_UV") {
        return expand_home(&p);
    }
    let h = home();
    [
        h.join(".local/bin/uv"),
        h.join(".cargo/bin/uv"),
        PathBuf::from("/opt/homebrew/bin/uv"),
        PathBuf::from("/usr/local/bin/uv"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .unwrap_or_else(|| PathBuf::from("uv"))
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 client — loopback only, one request per connection.
// Dependency-free on purpose: every call is a small JSON body to our own
// hub on 127.0.0.1.
// ---------------------------------------------------------------------------

/// A hub reply: HTTP status + parsed JSON body (`Null` if empty / not JSON).
pub struct Reply {
    pub status: u16,
    pub body: Value,
}

pub fn request(
    method: &str,
    path: &str,
    body: Option<&Value>,
    timeout: Duration,
) -> Result<Reply, String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], HUB_PORT));
    let mut stream = TcpStream::connect_timeout(&addr, timeout.min(Duration::from_secs(2)))
        .map_err(|e| format!("hub unreachable: {e}"))?;
    stream.set_read_timeout(Some(timeout)).ok();
    stream.set_write_timeout(Some(timeout)).ok();
    let payload = body.map(Value::to_string).unwrap_or_default();
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{HUB_PORT}\r\nAccept: application/json\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.write_all(payload.as_bytes()))
        .map_err(|e| format!("hub write: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("hub read: {e}"))?;
    parse_response(&raw)
}

fn parse_response(raw: &[u8]) -> Result<Reply, String> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("hub reply has no header end")?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .ok_or("hub reply has no status line")?;
    let chunked = lines.clone().any(|l| {
        l.split_once(':').is_some_and(|(k, v)| {
            k.eq_ignore_ascii_case("transfer-encoding") && v.trim().eq_ignore_ascii_case("chunked")
        })
    });
    let mut body = raw[split + 4..].to_vec();
    if chunked {
        body = dechunk(&body);
    }
    let body = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&body).unwrap_or(Value::Null)
    };
    Ok(Reply { status, body })
}

fn dechunk(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let Some(eol) = data.windows(2).position(|w| w == b"\r\n") else { break };
        let size = std::str::from_utf8(&data[..eol])
            .ok()
            .and_then(|s| usize::from_str_radix(s.split(';').next().unwrap_or("").trim(), 16).ok())
            .unwrap_or(0);
        data = &data[eol + 2..];
        if size == 0 || data.len() < size {
            break;
        }
        out.extend_from_slice(&data[..size]);
        data = data.get(size + 2..).unwrap_or(&[]);
    }
    out
}

/// What `GET /api/hello` says about port 8787.
enum Hello {
    Wzrd { pid: Option<u32>, version: Option<String>, usage: Option<Value> },
    Foreign(String),
    Nothing(String),
}

fn hello() -> Hello {
    match request("GET", "/api/hello", None, HELLO_TIMEOUT) {
        Ok(r) if r.status == 200 && r.body.get("app").and_then(Value::as_str) == Some("wzrd-hub") => {
            Hello::Wzrd {
                pid: r.body.get("pid").and_then(Value::as_u64).map(|p| p as u32),
                version: r.body.get("version").map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                }),
                usage: r.body.get("usage").cloned(),
            }
        }
        Ok(r) => Hello::Foreign(format!(
            "port {HUB_PORT} is taken by something that isn't a WZRD hub (HTTP {})",
            r.status
        )),
        Err(e) => Hello::Nothing(e),
    }
}

/// Why a running hub counts as in use (`hello`'s `usage`), or `None` when
/// nothing is using it. A hub that doesn't report `usage` predates it: in use.
fn in_use(usage: Option<&Value>) -> Option<String> {
    let Some(u) = usage.filter(|u| u.is_object()) else {
        return Some("it predates the usage report (restart it once by hand)".into());
    };
    let n = |k: &str| u.get(k).and_then(Value::as_u64).unwrap_or(0);
    if n("jobs") > 0 {
        return Some(format!("{} job(s) running", n("jobs")));
    }
    if n("inflight") > 0 {
        return Some(format!("{} call(s) in flight", n("inflight")));
    }
    if n("mcp_streams") > 0 {
        return Some(format!("{} MCP client(s) connected", n("mcp_streams")));
    }
    match u.get("mcp_idle_s").and_then(Value::as_f64) {
        Some(s) if s < AGENT_RECENT.as_secs_f64() => Some(format!("an agent called {s:.0} s ago")),
        _ => None,
    }
}

/// `hub.lock`'s pid, if the lock exists and that process is alive.
fn live_lock_pid() -> Option<u32> {
    let text = std::fs::read_to_string(wzrd_dir().join("hub.lock")).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    let pid = v.get("pid")?.as_u64()? as u32;
    pid_alive(pid).then_some(pid)
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        // Signal 0: existence + permission check, sends nothing.
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

impl Hub {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            status: Mutex::new(HubStatus {
                state: "starting",
                pid: None,
                version: None,
                media_root: media_root().to_string_lossy().into_owned(),
                error: None,
            }),
            spawning: Mutex::new(()),
        })
    }

    pub fn status(&self) -> HubStatus {
        self.status.lock().expect("hub status lock").clone()
    }

    fn set(&self, app: &AppHandle, next: HubStatus) {
        let mut cur = self.status.lock().expect("hub status lock");
        if *cur != next {
            log::info!("hub: {} {}", next.state, next.error.as_deref().unwrap_or(""));
            *cur = next.clone();
            drop(cur);
            let _ = app.emit("hub:status", next);
        }
    }

    fn status_from(&self, h: &Hello) -> HubStatus {
        let media_root = media_root().to_string_lossy().into_owned();
        match h {
            Hello::Wzrd { pid, version, .. } => HubStatus {
                state: "up",
                pid: *pid,
                version: version.clone(),
                media_root,
                error: None,
            },
            Hello::Foreign(e) => HubStatus {
                state: "foreign",
                pid: None,
                version: None,
                media_root,
                error: Some(e.clone()),
            },
            Hello::Nothing(e) => HubStatus {
                state: "down",
                pid: None,
                version: None,
                media_root,
                error: Some(e.clone()),
            },
        }
    }

    /// App startup: restart a hub nothing is using (it may run stale code),
    /// else attach or spawn as `ensure` does. Blocking.
    fn startup(&self, app: &AppHandle) {
        if let Hello::Wzrd { pid, usage, .. } = hello() {
            let pid = pid.map_or_else(|| "?".into(), |p| p.to_string());
            match in_use(usage.as_ref()) {
                Some(why) => log::info!("hub: attaching to pid {pid}, not restarting — {why}"),
                None => {
                    log::info!("hub: pid {pid} is unused — restarting it so it runs current code");
                    if let Err(e) = self.restart(app) {
                        log::warn!("hub: startup restart failed: {e}");
                    } else {
                        return;
                    }
                }
            }
        }
        self.ensure(app);
    }

    /// Attach or spawn (L4). Blocking — call off the main thread.
    pub fn ensure(&self, app: &AppHandle) {
        let _guard = self.spawning.lock().expect("hub spawn lock");
        let h = hello();
        if !matches!(h, Hello::Nothing(_)) {
            self.set(app, self.status_from(&h));
            return;
        }
        if let Some(pid) = live_lock_pid() {
            log::info!("hub: lock held by live pid {pid} — waiting for it to answer");
            if self.wait_up(app, Some(pid)) {
                return;
            }
            // It died without answering (a hub shutting down): spawn.
            log::info!("hub: pid {pid} exited without answering — spawning");
        }
        if let Err(e) = spawn_detached() {
            self.set(app, HubStatus { state: "down", error: Some(e), ..self.status() });
            return;
        }
        self.wait_up(app, None);
    }

    /// Wait for `hello` to answer. With `pid` (a lock holder we didn't
    /// spawn), give up early — `false` — if that process dies first.
    fn wait_up(&self, app: &AppHandle, pid: Option<u32>) -> bool {
        self.set(app, HubStatus { state: "starting", pid, error: None, ..self.status() });
        let deadline = Instant::now() + SPAWN_WAIT;
        loop {
            let h = hello();
            if !matches!(h, Hello::Nothing(_)) {
                self.set(app, self.status_from(&h));
                return true;
            }
            if pid.is_some_and(|p| !pid_alive(p)) {
                return false;
            }
            if Instant::now() > deadline {
                let log = wzrd_dir().join("hub.log");
                self.set(
                    app,
                    HubStatus {
                        state: "down",
                        error: Some(format!(
                            "hub did not answer within {} s — see {}",
                            SPAWN_WAIT.as_secs(),
                            log.display()
                        )),
                        ..self.status()
                    },
                );
                return true;
            }
            std::thread::sleep(Duration::from_millis(400));
        }
    }

    /// SIGTERM the running hub (by `hello`'s pid, else the lock's), wait for
    /// the port to go quiet, spawn a fresh one.
    pub fn restart(&self, app: &AppHandle) -> Result<(), String> {
        {
            let _guard = self.spawning.lock().expect("hub spawn lock");
            let pid = match hello() {
                Hello::Wzrd { pid, .. } => pid,
                Hello::Foreign(e) => return Err(e),
                Hello::Nothing(_) => None,
            }
            .or_else(live_lock_pid);
            if let Some(pid) = pid {
                log::info!("hub: restarting — SIGTERM {pid}");
                let _ = std::process::Command::new("kill").arg(pid.to_string()).status();
                // uvicorn shuts down gracefully: it waits for open requests,
                // incl. a job long-poll (≤ 20 s + slack).
                let gone = |secs: u64| {
                    let deadline = Instant::now() + Duration::from_secs(secs);
                    while pid_alive(pid) || !matches!(hello(), Hello::Nothing(_)) {
                        if Instant::now() >= deadline {
                            return false;
                        }
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    true
                };
                // A hub older than the SIGTERM fix can sit in that graceful
                // wait for good (the app's own long-polls keep arriving), and
                // `ensure` would then re-attach to the dying process. Restart
                // is explicit: kill it (sqlite is crash-safe; a job it was
                // running shows as lost).
                if !gone(30) {
                    log::warn!("hub: {pid} ignored SIGTERM for 30 s — SIGKILL");
                    let _ = std::process::Command::new("kill").args(["-9", &pid.to_string()]).status();
                    gone(5);
                }
            }
            self.set(app, HubStatus { state: "starting", pid: None, error: None, ..self.status() });
        }
        self.ensure(app);
        Ok(())
    }

    /// Start-up (`startup`), then re-check `hello` every few seconds for the
    /// app's life. A hub that died (idle exit, crash) is respawned
    /// (`RESPAWN_EVERY`): agents talk to it directly, so a down lamp alone
    /// left them without tools until someone pressed Restart hub. A foreign
    /// answer on the port is never respawned over.
    pub fn spawn_monitor(self: &Arc<Self>, app: AppHandle) {
        let hub = Arc::clone(self);
        let _ = std::thread::Builder::new().name("hub-monitor".into()).spawn(move || {
            hub.startup(&app);
            let mut last_respawn = Instant::now();
            loop {
                std::thread::sleep(MONITOR_EVERY);
                if hub.spawning.try_lock().is_err() {
                    continue; // a spawn/restart owns the lamp right now
                }
                let h = hello();
                let down = matches!(h, Hello::Nothing(_));
                hub.set(&app, hub.status_from(&h));
                if down && last_respawn.elapsed() >= RESPAWN_EVERY {
                    last_respawn = Instant::now();
                    log::info!("hub: down while the app runs — respawning");
                    hub.ensure(&app);
                }
            }
        });
    }
}

/// The spawned hub's `PATH`: the app's own, plus where Homebrew puts ffmpeg.
/// A Finder-launched app has only the system folders, and the hub runs `ffmpeg`
/// by name. A terminal's order is kept, so its choice of ffmpeg wins.
fn hub_path(current: Option<std::ffi::OsString>) -> std::ffi::OsString {
    let current = current.unwrap_or_default();
    let mut dirs: Vec<PathBuf> = std::env::split_paths(&current).collect();
    for extra in ["/opt/homebrew/bin", "/usr/local/bin"] {
        let extra = PathBuf::from(extra);
        if !dirs.contains(&extra) {
            dirs.push(extra);
        }
    }
    std::env::join_paths(dirs).unwrap_or(current)
}

/// Launch `uv run --directory <repo> --extra mcp --extra engine --extra
/// islands python -m wzrd_mcp` in its own process
/// group (so app quit / Ctrl-C doesn't take it down), stdin closed, output
/// appended to `.wzrd/hub.log`. A reaper thread waits on it so an exit
/// while the app runs leaves no zombie; after the app quits, launchd
/// inherits it.
fn spawn_detached() -> Result<(), String> {
    let repo = repo_dir();
    let uv = uv_path();
    let dir = wzrd_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    let log_path = dir.join("hub.log");
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| format!("opening {}: {e}", log_path.display()))?;
    let log2 = log.try_clone().map_err(|e| format!("{e}"))?;
    let mut cmd = std::process::Command::new(&uv);
    // The extras: a plain `uv run` on a fresh venv lacks fastmcp.
    cmd.args(["run", "--directory"])
        .arg(&repo)
        .args(["--extra", "mcp", "--extra", "engine", "--extra", "islands"])
        .args(["python", "-m", "wzrd_mcp"])
        .env("PATH", hub_path(std::env::var_os("PATH")))
        .current_dir(&repo)
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log2);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawning hub ({} in {}): {e}", uv.display(), repo.display()))?;
    log::info!(
        "hub: spawned pid {} ({} run --directory {} --extra … python -m wzrd_mcp; log {})",
        child.id(),
        uv.display(),
        repo.display(),
        log_path.display()
    );
    let _ = std::thread::Builder::new()
        .name("hub-reaper".into())
        .spawn(move || {
            if let Ok(s) = child.wait() {
                log::info!("hub process exited ({s})");
            }
        });
    Ok(())
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

#[tauri::command]
pub fn hub_status(hub: tauri::State<'_, Arc<Hub>>) -> HubStatus {
    hub.status()
}

/// Attach or spawn now (the lamp's click when down). Async: off the main
/// thread, it can take seconds.
#[tauri::command]
pub async fn hub_ensure(app: AppHandle, hub: tauri::State<'_, Arc<Hub>>) -> Result<HubStatus, String> {
    let hub = Arc::clone(&hub);
    crate::blocking(move || {
        hub.ensure(&app);
        Ok(hub.status())
    })
    .await
}

#[tauri::command]
pub async fn hub_restart(app: AppHandle, hub: tauri::State<'_, Arc<Hub>>) -> Result<HubStatus, String> {
    let hub = Arc::clone(&hub);
    crate::blocking(move || {
        hub.restart(&app)?;
        Ok(hub.status())
    })
    .await
}

/// The thin `/api` client: one JSON call to the hub. `path` must start with
/// `/api/`. Non-2xx → `Err(<the hub's {error}> or "HTTP n")`.
#[tauri::command]
pub async fn hub_call(method: String, path: String, body: Option<Value>) -> Result<Value, String> {
    crate::blocking(move || hub_call_in(&method, &path, body.as_ref())).await
}

/// `hub_call` body — also the devport's entry.
pub fn hub_call_in(method: &str, path: &str, body: Option<&Value>) -> Result<Value, String> {
    if !path.starts_with("/api/") {
        return Err(format!("hub_call: {path:?} is not an /api/ path"));
    }
    let method = method.to_ascii_uppercase();
    if !matches!(method.as_str(), "GET" | "POST" | "PUT" | "DELETE") {
        return Err(format!("hub_call: method {method:?}"));
    }
    // Long-poll job feeds may hold the request open; give them room.
    let r = request(&method, path, body, Duration::from_secs(60))?;
    if (200..300).contains(&r.status) {
        Ok(r.body)
    } else {
        Err(r
            .body
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("hub: HTTP {} on {method} {path}", r.status)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_finder_launch_finds_homebrew_and_a_terminal_keeps_its_order() {
        let finder = hub_path(Some("/usr/bin:/bin".into()));
        assert_eq!(finder, std::ffi::OsString::from("/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin"));
        let terminal = hub_path(Some("/opt/homebrew/bin:/usr/bin".into()));
        assert_eq!(terminal, std::ffi::OsString::from("/opt/homebrew/bin:/usr/bin:/usr/local/bin"));
    }

    #[test]
    fn startup_restarts_only_a_hub_nothing_uses() {
        let idle = json!({"inflight": 0, "jobs": 0, "mcp_streams": 0, "mcp_idle_s": null});
        assert_eq!(in_use(Some(&idle)), None);
        let stale_agent = json!({"inflight": 0, "jobs": 0, "mcp_streams": 0, "mcp_idle_s": 3600.0});
        assert_eq!(in_use(Some(&stale_agent)), None);
        for busy in [
            json!({"inflight": 0, "jobs": 1, "mcp_streams": 0, "mcp_idle_s": null}),
            json!({"inflight": 2, "jobs": 0, "mcp_streams": 0, "mcp_idle_s": null}),
            json!({"inflight": 0, "jobs": 0, "mcp_streams": 1, "mcp_idle_s": null}),
            json!({"inflight": 0, "jobs": 0, "mcp_streams": 0, "mcp_idle_s": 30.0}),
        ] {
            assert!(in_use(Some(&busy)).is_some(), "{busy}");
        }
        assert!(in_use(None).is_some(), "an old hub without `usage` is left alone");
    }

    #[test]
    fn parses_plain_and_chunked_replies() {
        let r = parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"a\": true}").unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.body, json!({"a": true}));
        let r = parse_response(
            b"HTTP/1.1 404 Not Found\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"err\r\n9\r\nor\": \"x\"}\r\n0\r\n\r\n",
        )
        .unwrap();
        assert_eq!(r.status, 404);
        assert_eq!(r.body, json!({"error": "x"}));
    }
}
