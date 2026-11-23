//! The rig check behind the LED lamp: Mac → Pi (ledctl) → Gledopto (LEDs),
//! WZRD's wall colours, the AKAI and audio, one row per hop, each with the
//! one fix that usually works (start ledctl, bring the cable up, reboot the
//! Gledopto, make ledctl listen to WZRD).
//!
//! Everything about the Pi is asked on the Pi over SSH, in one round trip,
//! with the operator's own keys (`BatchMode`, so it never prompts). The Mac
//! never needs ledctl's password, and the repo holds no address: the SSH
//! login is per machine in `settings.json` → `led_rig.ssh` (until the first
//! check saves one, the repo `.env`'s `PI_SSH`), the Pi's addresses come from
//! the Pi, and the Gledopto's from ledctl's own config there.

use std::collections::HashMap;
use std::net::{TcpStream, ToSocketAddrs};
use std::process::Command;
use std::time::Duration;

use serde_json::{json, Value};
use tauri::AppHandle;

use crate::{hub, led, projects};

const KEY: &str = "led_rig";

/// On the Pi: ledctl's env (its password), `api PATH [curl args]` against
/// ledctl, and `$gl`, the Gledopto's host from the config the service runs.
const PRELUDE: &str = r#"
cd "$HOME/audio_LED/Animated_LED" 2>/dev/null && { set -a; . ./.env 2>/dev/null; set +a; }
api() { p=$1; shift; curl -s -m 2 -H "Cookie: ledctl_auth=$LEDCTL_PASSWORD" "$@" "localhost:8000$p"; }
cfg=$(systemctl cat ledctl 2>/dev/null | grep -o 'config/[A-Za-z0-9._-]*\.yaml' | head -1)
gl=$(sed -n '/^controllers:/,/^[a-z]/p' "${cfg:-config/config.pi.yaml}" 2>/dev/null | grep -m1 'host:' | awk '{print $2}')
"#;

/// Every reading, each under an `@@name` line.
const PROBE: &str = r#"
echo @@lan; ip -4 -br addr show wlan0 | awk '{print $3}' | cut -d/ -f1
echo @@ts; tailscale ip -4 2>/dev/null | head -1
echo @@wifi; nmcli -t -f active,ssid dev wifi 2>/dev/null | grep '^yes' | cut -d: -f2
echo @@ledctl; systemctl is-active ledctl
echo @@eth; ip -br addr show eth0
echo @@gledopto; [ -n "$gl" ] && curl -s -m 2 "http://$gl/json/info"
echo; echo @@wzrd; api /wzrd
echo; echo @@state; api /state
echo; echo @@audio; api /audio/state
echo; echo @@masters; api /masters
"#;

/// A fix: the command on the Pi and how long the thing takes to come up.
fn fix_script(action: &str) -> Option<(&'static str, u64)> {
    Some(match action {
        "start_ledctl" => ("sudo -n systemctl restart ledctl", 6),
        "eth_up" => ("sudo -n nmcli con up gledopto-eth", 3),
        "reboot_gledopto" => (r#"[ -n "$gl" ] && curl -s -m 4 "http://$gl/reset" >/dev/null"#, 12),
        "listen_on" => (r#"api /wzrd -X PATCH -H 'Content-Type: application/json' -d '{"listen":true}' >/dev/null"#, 0),
        _ => return None,
    })
}

/// `user@host`, never an ssh option.
fn valid_login(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('-') && s.chars().all(|c| c.is_ascii_alphanumeric() || "._@-".contains(c))
}

/// The saved login, else the repo `.env`'s `PI_SSH` (what the old terminal wizard wrote).
fn saved_login(app: &AppHandle) -> String {
    if let Some(s) = projects::read_settings(app).pointer("/led_rig/ssh").and_then(Value::as_str) {
        return s.to_string();
    }
    std::fs::read_to_string(hub::repo_dir().join(".env"))
        .ok()
        .and_then(|env| {
            env.lines()
                .find_map(|l| l.trim().strip_prefix("PI_SSH="))
                .map(|v| v.trim().trim_matches(['"', '\'']).to_string())
        })
        .unwrap_or_default()
}

/// Run `script` on the Pi. `Err` only when SSH itself fails (exit 255) or,
/// with `strict`, when the script fails.
fn ssh(login: &str, script: &str, strict: bool) -> Result<String, String> {
    let out = Command::new("/usr/bin/ssh")
        .args(["-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "--", login, script])
        .output()
        .map_err(|e| format!("ssh: {e}"))?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    let last = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
    if out.status.code() == Some(255) || (strict && !out.status.success()) {
        return Err(if last.is_empty() { format!("exit {:?}", out.status.code()) } else { last });
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn sections(out: &str) -> HashMap<String, String> {
    let mut map: HashMap<String, String> = HashMap::new();
    let mut cur: Option<String> = None;
    for line in out.lines() {
        if let Some(name) = line.strip_prefix("@@") {
            cur = Some(name.trim().to_string());
            map.entry(name.trim().to_string()).or_default();
        } else if let Some(entry) = cur.as_ref().and_then(|k| map.get_mut(k)) {
            if !line.trim().is_empty() {
                if !entry.is_empty() {
                    entry.push('\n');
                }
                entry.push_str(line.trim());
            }
        }
    }
    map
}

fn row(id: &str, label: &str, status: &str, detail: impl Into<String>, fix: Option<(&str, &str)>) -> Value {
    json!({
        "id": id, "label": label, "status": status, "detail": detail.into(),
        "fix": fix.map(|(action, label)| json!({ "action": action, "label": label })),
    })
}

fn tcp_ok(host: &str, port: u16) -> bool {
    (host, port)
        .to_socket_addrs()
        .ok()
        .and_then(|mut a| a.next())
        .is_some_and(|a| TcpStream::connect_timeout(&a, Duration::from_millis(1500)).is_ok())
}

/// `Some(direct)` from `tailscale ping`; `None` without the CLI or a pong.
fn tailscale_direct(ip: &str) -> Option<bool> {
    let cli = [
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        "/usr/local/bin/tailscale",
        "/opt/homebrew/bin/tailscale",
    ]
    .into_iter()
    .find(|p| std::path::Path::new(p).exists())?;
    let out = Command::new(cli).args(["ping", "-c", "3", ip]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let pong = text.lines().filter(|l| l.contains("pong")).last()?;
    Some(!pong.contains("via DERP"))
}

/// The address this Mac should send to, and the Pi row.
fn reach(s: &HashMap<String, String>) -> (Option<String>, Value) {
    let get = |k: &str| s.get(k).map(|v| v.lines().next().unwrap_or("").to_string()).unwrap_or_default();
    let (lan, ts, wifi) = (get("lan"), get("ts"), get("wifi"));
    if !lan.is_empty() && tcp_ok(&lan, 22) {
        return (Some(lan.clone()), row("pi", "Pi", "ok", format!("{lan} · same network"), None));
    }
    if ts.is_empty() {
        let why = format!("not on this Mac's network: join Wi-Fi \"{}\"", if wifi.is_empty() { "?" } else { &wifi });
        return (None, row("pi", "Pi", "bad", why, None));
    }
    let r = match tailscale_direct(&ts) {
        Some(true) => row("pi", "Pi", "ok", format!("{ts} · Tailscale, direct"), None),
        Some(false) => row(
            "pi",
            "Pi",
            "warn",
            format!("{ts} · Tailscale relay, too slow for the wall: join Wi-Fi \"{wifi}\""),
            None,
        ),
        None if tcp_ok(&ts, 22) => row("pi", "Pi", "ok", format!("{ts} · Tailscale"), None),
        None => row("pi", "Pi", "warn", format!("{ts} · Tailscale, path unknown"), None),
    };
    (Some(ts), r)
}

fn parse(v: Option<&String>) -> Value {
    v.and_then(|s| serde_json::from_str(s).ok()).unwrap_or(Value::Null)
}

fn num(v: &Value, ptr: &str) -> String {
    v.pointer(ptr).and_then(Value::as_f64).map(|n| format!("{n:.0}")).unwrap_or_else(|| "?".into())
}

fn check(app: &AppHandle, ssh_arg: Option<String>) -> Result<Value, String> {
    let login = ssh_arg.map(|s| s.trim().to_string()).unwrap_or_else(|| saved_login(app));
    if login.is_empty() {
        return Ok(json!({ "ssh": "", "addr": null, "page": null, "rows": [] }));
    }
    if !valid_login(&login) {
        return Err(format!("{login:?} is not an SSH login (user@host)"));
    }
    let out = match ssh(&login, &format!("{PRELUDE}{PROBE}"), false) {
        Ok(out) => out,
        Err(e) => {
            let r = row("pi", "Pi", "bad", format!("no SSH to {login}: {e}. Pi on? Tailscale on?"), None);
            return Ok(json!({ "ssh": login, "addr": null, "page": null, "rows": [r] }));
        }
    };
    let mut doc = projects::read_settings(app);
    if doc.pointer("/led_rig/ssh").and_then(Value::as_str) != Some(login.as_str()) {
        doc[KEY] = json!({ "ssh": login });
        projects::write_settings(app, &doc)?;
    }

    let s = sections(&out);
    let (addr, pi_row) = reach(&s);
    let mut rows = vec![pi_row];

    let running = s.get("ledctl").map(String::as_str) == Some("active");
    rows.push(if running {
        row("ledctl", "ledctl", "ok", "running", None)
    } else {
        let state = s.get("ledctl").filter(|v| !v.is_empty()).cloned().unwrap_or("not running".into());
        row("ledctl", "ledctl", "bad", state, Some(("start_ledctl", "Start")))
    });

    let eth: Vec<&str> = s.get("eth").map(|e| e.split_whitespace().collect()).unwrap_or_default();
    let info = parse(s.get("gledopto"));
    rows.push(if eth.is_empty() {
        row("leds", "LEDs", "bad", "the Pi has no ethernet port eth0", None)
    } else if eth.get(1) != Some(&"UP") {
        row("leds", "LEDs", "bad", "Pi's ethernet is down: plug the cable to the Gledopto", None)
    } else if eth.len() < 3 {
        row("leds", "LEDs", "bad", "cable in, but no address on it", Some(("eth_up", "Bring up")))
    } else if info.is_null() {
        row("leds", "LEDs", "bad", "the Gledopto doesn't answer (powered?)", None)
    } else if info.get("live") == Some(&Value::Bool(true)) {
        row("leds", "LEDs", "ok", "the Gledopto shows ledctl's frames", None)
    } else {
        row("leds", "LEDs", "warn", "the Gledopto plays its own preset", Some(("reboot_gledopto", "Reboot")))
    });

    let wzrd = parse(s.get("wzrd"));
    let link = led::saved(app);
    let link_host = link.target.rsplit_once(':').map_or(link.target.as_str(), |(h, _)| h);
    rows.push(if wzrd.is_null() {
        row("wall", "Wall", "skip", "ledctl doesn't answer", None)
    } else if wzrd.pointer("/status/connected") == Some(&Value::Bool(true)) {
        if wzrd.pointer("/settings/listen") != Some(&Value::Bool(true)) {
            row("wall", "Wall", "warn", "colours arrive, but ledctl ignores WZRD", Some(("listen_on", "Listen")))
        } else {
            let detail = format!(
                "{} packets/s, largest gap {} ms",
                num(&wzrd, "/status/packets_per_s"),
                num(&wzrd, "/status/max_gap_ms")
            );
            row("wall", "Wall", "ok", detail, None)
        }
    } else if !link.enabled {
        row("wall", "Wall", "warn", "the link is off: Connect above", None)
    } else if addr.as_deref().is_some_and(|a| a != link_host) {
        let detail = format!("the link sends to {link_host}, the Pi is at {}", addr.as_deref().unwrap_or("?"));
        row("wall", "Wall", "bad", detail, None)
    } else {
        row("wall", "Wall", "bad", "no colours arrive at ledctl", None)
    });

    let state = parse(s.get("state"));
    rows.push(if state.is_null() {
        row("akai", "AKAI", "skip", "ledctl doesn't answer", None)
    } else if state.pointer("/midi/clients").and_then(Value::as_u64).unwrap_or(0) > 0 {
        row("akai", "AKAI", "ok", "connected to ledctl", None)
    } else {
        row("akai", "AKAI", "warn", "not connected: press DEVICE on the AKAI (LEDs mode)", None)
    });

    let audio = parse(s.get("audio"));
    let react_off = parse(s.get("masters")).get("audio_reactivity").and_then(Value::as_f64) == Some(0.0);
    rows.push(if audio.is_null() {
        row("audio", "Audio", "skip", "ledctl doesn't answer", None)
    } else if audio.get("connected") != Some(&Value::Bool(true)) {
        let err = audio.get("error").and_then(Value::as_str).unwrap_or("");
        let detail = if err.is_empty() { "none: beats fall back to 120 bpm".to_string() } else { format!("none: {err}") };
        row("audio", "Audio", "warn", detail, None)
    } else if react_off {
        row("audio", "Audio", "warn", "arrives, but the audio react master is at 0", None)
    } else {
        let field = |k: &str| audio.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        row("audio", "Audio", "ok", format!("{} · {}", field("source"), field("device")), None)
    });

    let page = addr.as_ref().map(|a| format!("http://{a}:8000/"));
    Ok(json!({ "ssh": login, "addr": addr, "page": page, "rows": rows }))
}

fn fix(app: &AppHandle, action: &str) -> Result<(), String> {
    let (script, settle) = fix_script(action).ok_or_else(|| format!("unknown rig fix {action:?}"))?;
    let login = saved_login(app);
    if !valid_login(&login) {
        return Err("Run a check with the Pi's SSH login first.".into());
    }
    ssh(&login, &format!("{PRELUDE}{script}"), true)?;
    std::thread::sleep(Duration::from_secs(settle));
    Ok(())
}

/// The rig, hop by hop; `ssh` overrides (and, once it works, replaces) the saved login.
#[tauri::command]
pub async fn rig_check(app: AppHandle, ssh: Option<String>) -> Result<Value, String> {
    crate::blocking(move || check(&app, ssh)).await
}

/// One of the row fixes, run on the Pi; returns once the thing had time to come up.
#[tauri::command]
pub async fn rig_fix(app: AppHandle, action: String) -> Result<(), String> {
    crate::blocking(move || fix(&app, &action)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A login is handed to ssh as an argument: one that starts with `-`
    /// would be read as an option (`-oProxyCommand=…` runs a command).
    #[test]
    fn a_login_is_never_an_ssh_option() {
        assert!(valid_login("pi@raspberrypi"));
        assert!(valid_login("me@pi.tail-net.ts.net"));
        assert!(!valid_login("-oProxyCommand=touch /tmp/x"));
        assert!(!valid_login("pi@host; rm -rf ~"));
        assert!(!valid_login(""));
    }
}
