//! The MIDI relay: while a controller mode marked `relay` is active (the
//! "LEDs" mode), the controller's raw messages go to the LED server (ledctl)
//! instead of the webview, and ledctl's light values go to the controller.
//!
//! Contract **C-MIDI v1**, owned by ledctl (`docs/reference/midi-input.md` in
//! the `animated_LED` repo): one WebSocket, `ws://<host>:<port>/ws/midi`.
//! Out: one binary frame per MIDI message, its 3 bytes. In: binary frames
//! `[0x90, note, value]` = set that light. A new connection gets every light,
//! so the relay connects on entering the mode and closes on leaving it. The
//! password, if ledctl has one, rides the handshake as a cookie.
//!
//! The webview says when (`midi_relay`: the device and the controls WZRD
//! keeps for itself); the input callback asks [`Relay::take`] per message, so
//! a pad press never crosses the webview. The target is per machine in
//! `settings.json` → `led_midi: { host, port, password }`; with no host it is
//! the LED link's (`led_out.target`). The password is never logged or handed
//! back to the webview.

use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::{unbounded, Receiver, RecvTimeoutError, Sender};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, State};
use tungstenite::client::IntoClientRequest;
use tungstenite::http::HeaderValue;
use tungstenite::{Message, WebSocket};

use crate::midi::{Midi, Outgoing};
use crate::{led, projects};

const KEY: &str = "led_midi";
const DEFAULT_PORT: u16 = 8000;
const RETRY_EVERY: Duration = Duration::from_secs(1);
const CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);
/// How long the link thread waits on the controller before it looks at the
/// socket, and on the socket before it looks at the controller again.
const OUT_WAIT: Duration = Duration::from_millis(5);
const IN_WAIT: Duration = Duration::from_millis(1);
/// ledctl's close code for a missing or wrong password.
const CLOSE_UNAUTHORIZED: u16 = 4401;
/// A connection counts once ledctl sends its first light, or after this long:
/// a refused password is an accepted socket closed right away, and that must
/// not read as "connected" once a second.
const SETTLE: Duration = Duration::from_millis(300);

/// Which messages go to ledctl: the device's, minus the controls WZRD keeps.
#[derive(Clone)]
struct Route {
    device: String,
    /// `(is_cc, number)`.
    keep: Vec<(bool, u8)>,
}

enum Msg {
    Midi([u8; 3]),
    /// The route or the target changed: look again.
    Changed,
}

#[derive(Clone, PartialEq)]
struct Status {
    state: &'static str,
    detail: String,
}

struct Inner {
    route: Mutex<Option<Route>>,
    status: Mutex<Status>,
}

#[derive(Clone)]
pub struct Relay {
    inner: Arc<Inner>,
    tx: Sender<Msg>,
}

/// `note:68` / `cc:56` → `(is_cc, number)`.
fn parse_hw(hw: &str) -> Option<(bool, u8)> {
    let (kind, n) = hw.split_once(':')?;
    Some((kind == "cc", n.parse().ok()?))
}

/// A note or control-change message as `(is_cc, number)`.
fn control_of(bytes: &[u8]) -> Option<(bool, u8)> {
    match (bytes.first()? & 0xf0, bytes.len()) {
        (0x80 | 0x90, 3) => Some((false, bytes[1])),
        (0xb0, 3) => Some((true, bytes[1])),
        _ => None,
    }
}

impl Relay {
    pub fn start(app: &AppHandle, lights: Sender<Outgoing>) -> Self {
        let inner = Arc::new(Inner {
            route: Mutex::new(None),
            status: Mutex::new(Status { state: "off", detail: String::new() }),
        });
        let (tx, rx) = unbounded();
        let (app, shared) = (app.clone(), Arc::clone(&inner));
        if let Err(e) = std::thread::Builder::new().name("midi-relay".into()).spawn(move || run(app, rx, shared, lights)) {
            log::warn!("midi relay: no thread: {e}");
        }
        Self { inner, tx }
    }

    /// The input callback's question: is this message ledctl's? True = sent
    /// there, and the webview must not see it.
    pub fn take(&self, port: &str, bytes: &[u8]) -> bool {
        let route = self.inner.route.lock().unwrap();
        let Some(route) = route.as_ref() else { return false };
        let Some(control) = control_of(bytes) else { return false };
        if !port.to_lowercase().contains(&route.device) || route.keep.contains(&control) {
            return false;
        }
        let _ = self.tx.send(Msg::Midi([bytes[0], bytes[1], bytes[2]]));
        true
    }
}

/// Host, port and password of the ledctl server, from a `settings.json`
/// document. No `led_midi.host` = the LED link's host.
fn target(doc: &Value, led_target: &str) -> (String, u16, String) {
    let saved = doc.get(KEY);
    let text = |k: &str| saved.and_then(|s| s.get(k)).and_then(Value::as_str).unwrap_or_default().trim().to_string();
    let own = text("host");
    let host = if own.is_empty() { led_target.rsplit_once(':').map_or(led_target, |(h, _)| h).trim().to_string() } else { own };
    let port = saved.and_then(|s| s.get("port")).and_then(Value::as_u64).and_then(|p| u16::try_from(p).ok()).unwrap_or(DEFAULT_PORT);
    (host, port, text("password"))
}

type Socket = WebSocket<TcpStream>;

fn connect(app: &AppHandle) -> Result<Socket, String> {
    let (host, port, password) = target(&projects::read_settings(app), &led::saved(app).target);
    if host.is_empty() {
        return Err("no ledctl host set".into());
    }
    let addr = (host.as_str(), port).to_socket_addrs().map_err(|e| format!("{host}: {e}"))?.next().ok_or_else(|| format!("{host}: no address"))?;
    let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT).map_err(|e| format!("{host}:{port}: {e}"))?;
    // A pad press is 3 bytes: never wait to batch it.
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(CONNECT_TIMEOUT));
    let mut request = format!("ws://{host}:{port}/ws/midi").into_client_request().map_err(|e| e.to_string())?;
    if !password.is_empty() {
        let cookie = HeaderValue::from_str(&format!("ledctl_auth={password}")).map_err(|_| "the password has a character a cookie can't carry".to_string())?;
        request.headers_mut().insert("Cookie", cookie);
    }
    let (socket, _) = tungstenite::client(request, stream).map_err(|e| {
        let e = e.to_string();
        if e.contains("403") || e.contains("401") {
            "ledctl refused the password".to_string()
        } else {
            format!("{host}:{port}: {e}")
        }
    })?;
    let _ = socket.get_ref().set_read_timeout(Some(IN_WAIT));
    Ok(socket)
}

fn say(app: &AppHandle, inner: &Inner, state: &'static str, detail: String) {
    let next = Status { state, detail };
    let mut held = inner.status.lock().unwrap();
    if *held != next {
        log::info!("midi relay: {} {}", next.state, next.detail);
        let _ = app.emit("midi:relay", json!({ "state": next.state, "detail": next.detail }));
        *held = next;
    }
}

fn run(app: AppHandle, rx: Receiver<Msg>, inner: Arc<Inner>, lights: Sender<Outgoing>) {
    let mut socket: Option<Socket> = None;
    // Since when the socket is open, until it has been reported as connected.
    let mut unsettled: Option<Instant> = None;
    let mut next_try = Instant::now();
    loop {
        let route = inner.route.lock().unwrap().clone();
        let Some(route) = route else {
            // Off: hang up and sleep until the route changes.
            if let Some(mut s) = socket.take() {
                let _ = s.close(None);
            }
            say(&app, &inner, "off", String::new());
            if rx.recv().is_err() {
                return;
            }
            next_try = Instant::now();
            continue;
        };
        if socket.is_none() && Instant::now() >= next_try {
            match connect(&app) {
                Ok(s) => {
                    unsettled = Some(Instant::now());
                    socket = Some(s);
                }
                Err(e) => say(&app, &inner, "down", e),
            }
            next_try = Instant::now() + RETRY_EVERY;
        }
        let wait = if socket.is_some() { OUT_WAIT } else { next_try.saturating_duration_since(Instant::now()) };
        match rx.recv_timeout(wait) {
            Ok(Msg::Midi(bytes)) => {
                if let Some(s) = socket.as_mut() {
                    if let Err(e) = s.send(Message::Binary(bytes.to_vec())) {
                        say(&app, &inner, "down", e.to_string());
                        socket = None;
                    }
                }
            }
            Ok(Msg::Changed) => {
                // A new target or route: a fresh connection (which also resends every light).
                if let Some(mut s) = socket.take() {
                    let _ = s.close(None);
                }
                next_try = Instant::now();
                continue;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        let Some(s) = socket.as_mut() else { continue };
        let mut messages = Vec::new();
        let mut lost: Option<String> = None;
        loop {
            match s.read() {
                Ok(Message::Binary(b)) if b.len() == 3 && b[0] & 0xf0 == 0x90 && !route.keep.contains(&(false, b[1])) => messages.push(b),
                Ok(Message::Close(frame)) => {
                    let unauthorized = frame.is_some_and(|f| u16::from(f.code) == CLOSE_UNAUTHORIZED);
                    lost = Some(if unauthorized { "ledctl refused the password".into() } else { "ledctl closed the connection".into() });
                    break;
                }
                Ok(_) => {}
                Err(tungstenite::Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => break,
                Err(e) => {
                    lost = Some(e.to_string());
                    break;
                }
            }
        }
        if lost.is_none() && unsettled.is_some_and(|t| !messages.is_empty() || t.elapsed() >= SETTLE) {
            unsettled = None;
            say(&app, &inner, "connected", String::new());
        }
        if !messages.is_empty() {
            let _ = lights.send(Outgoing { port: route.device.clone(), messages });
        }
        if let Some(why) = lost {
            say(&app, &inner, "down", why);
            socket = None;
        }
    }
}

fn describe(app: &AppHandle, midi: &Midi) -> Value {
    let doc = projects::read_settings(app);
    let (host, port, password) = target(&doc, &led::saved(app).target);
    let own_host = doc.get(KEY).and_then(|s| s.get("host")).and_then(Value::as_str).is_some_and(|h| !h.trim().is_empty());
    let status = midi.relay.as_ref().map(|r| r.inner.status.lock().unwrap().clone());
    json!({
        "host": host,
        "ownHost": own_host,
        "port": port,
        "hasPassword": !password.is_empty(),
        "state": status.as_ref().map_or("off", |s| s.state),
        "detail": status.map(|s| s.detail).unwrap_or_default(),
    })
}

/// Turn the relay on for `device` (every message except the `keep` controls
/// goes to ledctl) or off.
#[tauri::command]
pub fn midi_relay(midi: State<'_, Midi>, active: bool, device: String, keep: Vec<String>) {
    let Some(relay) = midi.relay.as_ref() else { return };
    let route = (active && !device.is_empty()).then(|| Route { device: device.to_lowercase(), keep: keep.iter().filter_map(|k| parse_hw(k)).collect() });
    *relay.inner.route.lock().unwrap() = route;
    let _ = relay.tx.send(Msg::Changed);
}

#[tauri::command]
pub fn midi_relay_target(app: AppHandle, midi: State<'_, Midi>) -> Value {
    describe(&app, &midi)
}

/// Change where the relay connects. An empty `host` goes back to the LED
/// link's host; an empty `password` removes it.
#[tauri::command]
pub fn midi_relay_target_set(
    app: AppHandle,
    midi: State<'_, Midi>,
    host: Option<String>,
    port: Option<u16>,
    password: Option<String>,
) -> Result<Value, String> {
    let mut doc = projects::read_settings(&app);
    let mut saved = doc.get(KEY).filter(|s| s.is_object()).cloned().unwrap_or_else(|| json!({}));
    if let Some(h) = host {
        saved["host"] = json!(h.trim());
    }
    if let Some(p) = port {
        saved["port"] = json!(p);
    }
    if let Some(p) = password {
        saved["password"] = json!(p);
    }
    doc[KEY] = saved;
    projects::write_settings(&app, &doc)?;
    if let Some(relay) = midi.relay.as_ref() {
        let _ = relay.tx.send(Msg::Changed);
    }
    Ok(describe(&app, &midi))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The split that decides what WZRD still hears in the LEDs mode: a kept
    /// control and another device's messages stay, the rest goes to ledctl.
    #[test]
    fn only_the_devices_unkept_controls_are_taken() {
        let (tx, rx) = unbounded();
        let relay = Relay {
            inner: Arc::new(Inner { route: Mutex::new(None), status: Mutex::new(Status { state: "off", detail: String::new() }) }),
            tx,
        };
        assert!(!relay.take("APC MINI", &[0x90, 5, 127]), "off: nothing is taken");
        *relay.inner.route.lock().unwrap() = Some(Route { device: "apc mini".into(), keep: vec![parse_hw("note:68").unwrap(), parse_hw("cc:56").unwrap()] });
        assert!(relay.take("APC MINI", &[0x90, 5, 127]));
        assert!(relay.take("APC MINI", &[0xb0, 48, 64]));
        assert!(!relay.take("APC MINI", &[0x90, 68, 127]), "a mode button stays WZRD's");
        assert!(!relay.take("APC MINI", &[0x80, 68, 0]), "and so does its release");
        assert!(!relay.take("APC MINI", &[0xb0, 56, 64]), "fader 9 stays WZRD's");
        assert!(!relay.take("IAC Bus 1", &[0x90, 5, 127]), "another port is never forwarded");
        let sent: Vec<[u8; 3]> = rx.try_iter().filter_map(|m| if let Msg::Midi(b) = m { Some(b) } else { None }).collect();
        assert_eq!(sent, vec![[0x90, 5, 127], [0xb0, 48, 64]]);
    }

    /// No `led_midi` key: the LED link's host on port 8000, no password.
    #[test]
    fn the_target_defaults_to_the_led_links_host() {
        assert_eq!(target(&json!({}), "10.0.0.7:9100"), ("10.0.0.7".into(), 8000, String::new()));
        assert_eq!(target(&json!({}), "ledpi.local"), ("ledpi.local".into(), 8000, String::new()));
        let own = json!({ "led_midi": { "host": "127.0.0.1", "port": 8010, "password": "pw" } });
        assert_eq!(target(&own, "10.0.0.7:9100"), ("127.0.0.1".into(), 8010, "pw".into()));
    }
}
