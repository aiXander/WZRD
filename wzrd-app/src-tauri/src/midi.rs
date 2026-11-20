//! Hardware MIDI controllers: the bridge between CoreMIDI and the webview.
//!
//! WKWebView has no Web MIDI, so the shell opens the ports. It decides
//! nothing: every input message goes to the webview as a `midi:message`
//! event (`{port, bytes}`), where the mapper turns it into an operator
//! action (`src/state/midi.ts`), and `midi_send` writes the bytes the
//! mapper hands back (pad and button LEDs).
//!
//! One thread owns every connection. It rescans the ports once a second, so
//! a controller plugged in (or back in) mid-show connects by itself, and
//! emits `midi:ports` whenever the list changes. `WZRD_MIDI=0` opts out.
//!
//! The mapping is one machine-wide file, `~/WZRD/midi.json`. A controller's
//! template (its hardware layout and a preset mapping) ships in
//! `library/midi/` and is compiled in, so a Finder-launched app needs no
//! repo path.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::{unbounded, Receiver, RecvTimeoutError, Sender};
use midir::{Ignore, MidiInput, MidiInputConnection, MidiOutput, MidiOutputConnection};
use serde::Serialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, State};

use crate::files;
use crate::midi_relay::Relay;

const CLIENT: &str = "WZRD";
const SCAN_EVERY: Duration = Duration::from_secs(1);
const TEMPLATES: &[&str] = &[include_str!("../../../library/midi/apc-mini.json")];

#[derive(Clone, Default, PartialEq, Serialize)]
pub struct Ports {
    inputs: Vec<String>,
    outputs: Vec<String>,
}

/// Bytes for every output port whose name contains `port` (case-insensitive).
pub struct Outgoing {
    pub port: String,
    pub messages: Vec<Vec<u8>>,
}

pub struct Midi {
    tx: Option<Sender<Outgoing>>,
    ports: Arc<Mutex<Ports>>,
    /// The LEDs mode's forwarder (`midi_relay.rs`); none with `WZRD_MIDI=0`.
    pub relay: Option<Relay>,
}

impl Midi {
    /// Call on the main thread: CoreMIDI delivers its "a device came or went"
    /// notices on the run loop of the thread that made the process's first
    /// client, and without them the port list never changes.
    pub fn start(app: &AppHandle) -> Self {
        let ports = Arc::new(Mutex::new(Ports::default()));
        if std::env::var("WZRD_MIDI").is_ok_and(|v| v == "0") {
            return Self { tx: None, ports, relay: None };
        }
        match MidiInput::new(CLIENT) {
            Ok(client) => std::mem::forget(client),
            Err(e) => log::warn!("midi: no client: {e}"),
        }
        let (tx, rx) = unbounded();
        let relay = Relay::start(app, tx.clone());
        let (app, shared, taker) = (app.clone(), Arc::clone(&ports), relay.clone());
        let spawned = std::thread::Builder::new().name("midi".into()).spawn(move || run(app, rx, shared, taker));
        if let Err(e) = spawned {
            log::warn!("midi: no thread: {e}");
        }
        Self { tx: Some(tx), ports, relay: Some(relay) }
    }
}

fn run(app: AppHandle, rx: Receiver<Outgoing>, shared: Arc<Mutex<Ports>>, relay: Relay) {
    let mut inputs: HashMap<String, MidiInputConnection<()>> = HashMap::new();
    let mut outputs: HashMap<String, MidiOutputConnection> = HashMap::new();
    // One client each for listing ports, kept for good: the CoreMIDI backend
    // never disposes a client, so one made per scan piles up in the MIDI
    // server (two a second) until the hardware port stops delivering.
    let (in_probe, out_probe) = (MidiInput::new(CLIENT).ok(), MidiOutput::new(CLIENT).ok());
    let mut next_scan = Instant::now();
    loop {
        if Instant::now() >= next_scan {
            if let Some(probe) = &in_probe {
                scan_inputs(&app, &relay, probe, &mut inputs);
            }
            if let Some(probe) = &out_probe {
                scan_outputs(probe, &mut outputs);
            }
            let now = Ports { inputs: sorted(inputs.keys()), outputs: sorted(outputs.keys()) };
            let mut held = shared.lock().unwrap();
            if *held != now {
                log::info!("midi: in {:?} · out {:?}", now.inputs, now.outputs);
                *held = now.clone();
                let _ = app.emit("midi:ports", &now);
            }
            next_scan = Instant::now() + SCAN_EVERY;
        }
        match rx.recv_timeout(next_scan.saturating_duration_since(Instant::now())) {
            Ok(out) => {
                let want = out.port.to_lowercase();
                for (name, conn) in outputs.iter_mut().filter(|(n, _)| n.to_lowercase().contains(&want)) {
                    for m in &out.messages {
                        if let Err(e) = conn.send(m) {
                            log::debug!("midi: send to {name}: {e}");
                            break;
                        }
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn sorted<'a>(names: impl Iterator<Item = &'a String>) -> Vec<String> {
    let mut v: Vec<String> = names.cloned().collect();
    v.sort();
    v
}

/// Connect every input port that is new, drop every one that is gone.
fn scan_inputs(app: &AppHandle, relay: &Relay, probe: &MidiInput, held: &mut HashMap<String, MidiInputConnection<()>>) {
    let names: Vec<String> = probe.ports().iter().filter_map(|p| probe.port_name(p).ok()).collect();
    held.retain(|name, _| names.contains(name));
    for name in names {
        if held.contains_key(&name) {
            continue;
        }
        // A connection consumes its client.
        let Ok(mut client) = MidiInput::new(CLIENT) else { continue };
        client.ignore(Ignore::All);
        let Some(port) = client.ports().into_iter().find(|p| client.port_name(p).is_ok_and(|n| n == name)) else { continue };
        let (app, from, relay) = (app.clone(), name.clone(), relay.clone());
        let connected = client.connect(
            &port,
            "wzrd-in",
            move |_stamp, bytes, _| {
                // The LEDs mode: the message is ledctl's, not the webview's.
                if relay.take(&from, bytes) {
                    return;
                }
                let _ = app.emit("midi:message", json!({ "port": from, "bytes": bytes }));
            },
            (),
        );
        match connected {
            Ok(conn) => {
                held.insert(name, conn);
            }
            Err(e) => log::warn!("midi: could not open input {name}: {e}"),
        }
    }
}

fn scan_outputs(probe: &MidiOutput, held: &mut HashMap<String, MidiOutputConnection>) {
    let names: Vec<String> = probe.ports().iter().filter_map(|p| probe.port_name(p).ok()).collect();
    held.retain(|name, _| names.contains(name));
    for name in names {
        if held.contains_key(&name) {
            continue;
        }
        let Ok(client) = MidiOutput::new(CLIENT) else { continue };
        let Some(port) = client.ports().into_iter().find(|p| client.port_name(p).is_ok_and(|n| n == name)) else { continue };
        match client.connect(&port, "wzrd-out") {
            Ok(conn) => {
                held.insert(name, conn);
            }
            Err(e) => log::warn!("midi: could not open output {name}: {e}"),
        }
    }
}

fn config_path() -> PathBuf {
    crate::hub::expand_home("~/WZRD/midi.json")
}

#[tauri::command]
pub fn midi_ports(midi: State<'_, Midi>) -> Ports {
    midi.ports.lock().unwrap().clone()
}

/// Write `messages` to the output ports whose name contains `port`: only the
/// controller's own, never another app's virtual bus.
#[tauri::command]
pub fn midi_send(midi: State<'_, Midi>, port: String, messages: Vec<Vec<u8>>) {
    if let Some(tx) = &midi.tx {
        let _ = tx.send(Outgoing { port, messages });
    }
}

/// The controller templates that ship with the app.
#[tauri::command]
pub fn midi_templates() -> Vec<Value> {
    TEMPLATES.iter().filter_map(|t| serde_json::from_str(t).ok()).collect()
}

/// The saved mapping; `null` when there is none yet. A file that exists but
/// doesn't parse is an error, so the app never saves over it.
#[tauri::command]
pub fn midi_config_read() -> Result<Option<Value>, String> {
    let path = config_path();
    if !path.exists() {
        return Ok(None);
    }
    files::read_json_object(&path).map(Some).ok_or_else(|| format!("{} is not valid JSON", path.display()))
}

#[tauri::command]
pub fn midi_config_write(doc: Value) -> Result<(), String> {
    let path = config_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    files::write_json_atomic(&path, &doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A template that stops parsing would silently ship a controller with no preset.
    #[test]
    fn every_shipped_template_parses_and_names_its_device() {
        let all = midi_templates();
        assert_eq!(all.len(), TEMPLATES.len());
        for t in all {
            assert!(t["match"].as_str().is_some_and(|m| !m.is_empty()));
            assert!(t["controls"].as_array().is_some_and(|c| !c.is_empty()));
            // A preset binding on a control the layout doesn't have could never fire.
            let hw: Vec<&str> = t["controls"].as_array().unwrap().iter().filter_map(|c| c["hw"].as_str()).collect();
            let bindings = t["bindings"].as_array().unwrap();
            assert!(!bindings.is_empty());
            for b in bindings {
                assert!(hw.contains(&b["hw"].as_str().unwrap()), "{b} names no control");
            }
        }
    }
}
