//! Stall recorder: names what froze the operator's UI (operator-ui.md "Stall
//! recorder"). Every finding is one `ui-stall:` line in the app log.
//!
//! The webview's own meter (`api/frameMonitor.ts`) runs in WebKit's content
//! process, so it sees the page's thread and its frames but not this
//! process's main thread, which carries every click, key and drag to the
//! page, every plain `#[tauri::command]` and every IPC reply. A main thread
//! that blocks freezes the operator's hands while the page keeps animating
//! and the engine holds 60 Hz. Three sources, one prefix:
//!
//! - [`timed`] wraps the invoke handler: a plain command that holds the main
//!   thread past [`COMMAND_WARN`] is named with its time.
//! - [`spawn_watchdog`] pings the main thread every [`PING_EVERY`]; a ping
//!   unanswered for [`STALL`] is a stall. One with no command running (AppKit,
//!   WebKit or Tauri's own work) is logged when it ends, with the last command
//!   before it; one inside a command is that command's line, unless it never
//!   returns.
//! - [`ui_stall_report`] logs what the page saw (a blocked page thread, or
//!   frames missing while it was free) with what the operator did just before.
//! - [`ui_freeze_mark`] is the operator's own note (the top bar's Lag button):
//!   one `ui-stall: MARK` line with the last [`RECENT`] of both sides.
//!
//! What it costs: on the main thread, each plain command pays two clock reads,
//! two uncontended locks and one short string; a ping is one queued block every
//! [`PING_EVERY`]. No line is written on the main thread: [`note`] hands it to
//! the writer thread, which keeps at most [`LINES_PER_SEC`] a second (a drag
//! that calls a slow command every frame would otherwise write the log file and
//! feed the Debug room 60 times a second). `WZRD_STALLWATCH=0` turns all of it
//! off, the page's half included.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use tauri::ipc::Invoke;
use tauri::{AppHandle, Runtime};

/// Half a frame at 60 Hz: a plain command slower than this is felt in a drag.
const COMMAND_WARN: Duration = Duration::from_millis(8);
const PING_EVERY: Duration = Duration::from_millis(100);
/// A main thread that takes this long to answer a ping is a stall.
const STALL: Duration = Duration::from_millis(100);
/// Longest a webview report line may be (it is the page's text).
const REPORT_MAX: usize = 600;
/// Longest the page's half of a freeze mark may be.
const MARK_MAX: usize = 1500;
/// `ui-stall` lines written per second; the rest are counted, not written.
const LINES_PER_SEC: u32 = 4;
/// How far back a freeze mark looks.
const RECENT: Duration = Duration::from_secs(15);
/// A command this slow is remembered for a freeze mark.
const SLOW_NOTE: Duration = Duration::from_millis(1);
const SLOW_RING: usize = 32;

/// `WZRD_STALLWATCH=0` turns the recorder off (to measure what it costs).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("WZRD_STALLWATCH").map_or(true, |v| v != "0"))
}

/// What the main thread's invoke handler is doing, for the watchdog.
struct Trace {
    running: Option<(String, Instant)>,
    /// The last finished command: name, when it ended, how long it took.
    last: Option<(String, Instant, Duration)>,
    /// Recent commands past [`SLOW_NOTE`], same shape, oldest first.
    slow: VecDeque<(String, Instant, Duration)>,
}

static TRACE: Mutex<Trace> = Mutex::new(Trace {
    running: None,
    last: None,
    slow: VecDeque::new(),
});

/// How long the main thread took to answer each recent ping: (sent, latency).
static PINGS: Mutex<VecDeque<(Instant, Duration)>> = Mutex::new(VecDeque::new());

fn record_ping(sent: Instant, latency: Duration) {
    let mut pings = PINGS.lock().unwrap_or_else(|e| e.into_inner());
    while pings.front().is_some_and(|(at, _)| at.elapsed() > RECENT) {
        pings.pop_front();
    }
    pings.push_back((sent, latency));
}

/// The writer thread's inbox: (the stall's length in ms, the line).
static LINES: OnceLock<crossbeam_channel::Sender<(f64, String)>> = OnceLock::new();
/// Lines that found the inbox full.
static OVERFLOW: AtomicU32 = AtomicU32::new(0);

/// Log one `ui-stall` line without writing on the calling thread.
fn note(stall_ms: f64, line: String) {
    match LINES.get() {
        Some(tx) => {
            if tx.try_send((stall_ms, line)).is_err() {
                OVERFLOW.fetch_add(1, Ordering::Relaxed);
            }
        }
        None => log::warn!("{line}"),
    }
}

/// Write [`note`]d lines, at most [`LINES_PER_SEC`] a second. What a second
/// holds back is one line when it ends: how many, and the longest of them.
fn spawn_writer() {
    let (tx, rx) = crossbeam_channel::bounded::<(f64, String)>(256);
    if LINES.set(tx).is_err() {
        return;
    }
    std::thread::Builder::new()
        .name("ui-stall-log".into())
        .spawn(move || {
            let mut second = Instant::now();
            let mut written = 0u32;
            let mut held = 0u32;
            let mut longest: Option<(f64, String)> = None;
            let flush = |held: &mut u32, longest: &mut Option<(f64, String)>| {
                let n = *held + OVERFLOW.swap(0, Ordering::Relaxed);
                *held = 0;
                let longest = longest.take();
                if n > 0 {
                    let tail = longest.map_or(String::new(), |(_, line)| {
                        format!(
                            "; the longest: {}",
                            line.trim_start_matches("ui-stall: ")
                        )
                    });
                    log::warn!("ui-stall: {n} more in that second, not written (limit {LINES_PER_SEC}/s){tail}");
                }
            };
            loop {
                match rx.recv_timeout(Duration::from_secs(1)) {
                    Ok((stall_ms, line)) => {
                        if second.elapsed() >= Duration::from_secs(1) {
                            flush(&mut held, &mut longest);
                            second = Instant::now();
                            written = 0;
                        }
                        if written < LINES_PER_SEC {
                            written += 1;
                            log::warn!("{line}");
                        } else {
                            held += 1;
                            if longest.as_ref().is_none_or(|(ms, _)| stall_ms > *ms) {
                                longest = Some((stall_ms, line));
                            }
                        }
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                        flush(&mut held, &mut longest)
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                }
            }
        })
        .expect("spawning the UI stall log writer");
}

fn trace() -> std::sync::MutexGuard<'static, Trace> {
    TRACE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Wrap the invoke handler so every command's time on the main thread is
/// known. An async command returns as soon as it is handed to a worker, so
/// only plain commands can show up here.
pub fn timed<R: Runtime>(
    handler: impl Fn(Invoke<R>) -> bool + Send + Sync + 'static,
) -> impl Fn(Invoke<R>) -> bool + Send + Sync + 'static {
    let on = enabled();
    move |invoke| {
        if !on || std::thread::current().name() != Some("main") {
            return handler(invoke);
        }
        let name = invoke.message.command().to_string();
        let started = Instant::now();
        trace().running = Some((name.clone(), started));
        let handled = handler(invoke);
        let took = started.elapsed();
        if took >= COMMAND_WARN {
            note(
                ms(took),
                format!(
                    "ui-stall: command {name} held the main thread {:.0} ms",
                    ms(took)
                ),
            );
        }
        let ended = Instant::now();
        let mut t = trace();
        t.running = None;
        if took >= SLOW_NOTE {
            if t.slow.len() == SLOW_RING {
                t.slow.pop_front();
            }
            t.slow.push_back((name.clone(), ended, took));
        }
        t.last = Some((name, ended, took));
        handled
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// What the main thread is in right now, as the stall line's tail, and
/// whether that is a command ([`timed`] names it with its full time).
fn blame() -> (String, bool) {
    let t = trace();
    match (&t.running, &t.last) {
        (Some((name, _)), _) => (format!("in command {name}"), true),
        (None, Some((name, ended, took))) => (
            format!(
                "no command running (AppKit, WebKit or Tauri work); last command {name} took {:.1} ms, ended {:.0} ms before",
                ms(*took),
                ms(ended.elapsed())
            ),
            false,
        ),
        (None, None) => ("no command running (AppKit, WebKit or Tauri work)".into(), false),
    }
}

/// Queue `pong` on the main thread. macOS goes through the main dispatch
/// queue, which also drains while a menu, a file dialog or a window drag runs
/// its own loop (Tauri's event loop does not, and would report those as
/// stalls). `false` = the app is quitting.
#[cfg(target_os = "macos")]
fn ping(_app: &AppHandle, pong: crossbeam_channel::Sender<Instant>) -> bool {
    use std::ffi::c_void;
    extern "C" {
        static _dispatch_main_q: c_void;
        fn dispatch_async_f(
            queue: *const c_void,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void),
        );
    }
    extern "C" fn answer(context: *mut c_void) {
        // SAFETY: `context` is the box leaked below, handed over exactly once.
        let pong = unsafe { Box::from_raw(context as *mut crossbeam_channel::Sender<Instant>) };
        let _ = pong.send(Instant::now());
    }
    let context = Box::into_raw(Box::new(pong)) as *mut c_void;
    // SAFETY: the main queue outlives the process; `answer` matches `dispatch_function_t`.
    unsafe { dispatch_async_f(&_dispatch_main_q as *const c_void, context, answer) };
    true
}

#[cfg(not(target_os = "macos"))]
fn ping(app: &AppHandle, pong: crossbeam_channel::Sender<Instant>) -> bool {
    app.run_on_main_thread(move || {
        let _ = pong.send(Instant::now());
    })
    .is_ok()
}

/// Watch the main thread for stalls for the life of the app.
pub fn spawn_watchdog(app: AppHandle) {
    if !enabled() {
        log::warn!("ui-stall: recorder off (WZRD_STALLWATCH=0): no stall lines, freeze marks carry no history");
        return;
    }
    spawn_writer();
    let sample = std::env::var("WZRD_STALL_SAMPLE").is_ok_and(|v| v != "0");
    if sample {
        log::info!("ui-stall: WZRD_STALL_SAMPLE on, a stall past 300 ms writes the main thread's stack to ~/WZRD/logs/stall-*.txt");
    }
    std::thread::Builder::new()
        .name("ui-stallwatch".into())
        .spawn(move || {
            let mut last_sample: Option<Instant> = None;
            loop {
                std::thread::sleep(PING_EVERY);
                let (tx, rx) = crossbeam_channel::bounded(1);
                let sent = Instant::now();
                if !ping(&app, tx) {
                    break;
                }
                if let Ok(at) = rx.recv_timeout(STALL) {
                    record_ping(sent, at.duration_since(sent));
                    continue;
                }
                // Stalled: say what it is in now, then wait it out.
                let (what, in_command) = blame();
                let mut answered = rx.recv_timeout(Duration::from_millis(200));
                if answered.is_err()
                    && sample
                    && last_sample.is_none_or(|t| t.elapsed() > Duration::from_secs(60))
                {
                    last_sample = Some(Instant::now());
                    sample_main_thread();
                }
                if answered.is_err() {
                    answered = rx.recv_timeout(Duration::from_secs(120));
                }
                if let Ok(at) = answered {
                    record_ping(sent, at.duration_since(sent));
                }
                match answered {
                    // A slow command already has its own line, with its full time.
                    Ok(_) if in_command => {}
                    Ok(at) => {
                        let blocked = ms(at.duration_since(sent));
                        note(
                            blocked,
                            format!("ui-stall: main thread blocked {blocked:.0} ms: {what}"),
                        );
                    }
                    Err(_) => note(
                        120_000.0,
                        format!("ui-stall: main thread still blocked after 120 s: {what}"),
                    ),
                }
            }
        })
        .expect("spawning the UI stall watchdog");
}

/// Opt-in (`WZRD_STALL_SAMPLE=1`): one second of this process's stacks, so a
/// long freeze with no command running still gets a name. Off by default:
/// `sample` pauses every thread at each sample, the render thread included.
fn sample_main_thread() {
    let Some(home) = std::env::var_os("HOME") else {
        return;
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let out = std::path::Path::new(&home)
        .join("WZRD/logs")
        .join(format!("stall-{stamp}.txt"));
    let pid = std::process::id().to_string();
    match std::process::Command::new("/usr/bin/sample")
        .args([pid.as_str(), "1", "20", "-file"])
        .arg(&out)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        Ok(_) => log::warn!(
            "ui-stall: sampling the stalled process into {}",
            out.display()
        ),
        Err(e) => log::warn!("ui-stall: could not run sample: {e}"),
    }
}

fn clean(text: String, max: usize) -> String {
    text.chars().filter(|c| !c.is_control()).take(max).collect()
}

/// The page's side of a stall (`api/frameMonitor.ts`): one line, already
/// worded there, and the stall's length. Async: nothing here needs the main thread.
#[tauri::command(async)]
pub fn ui_stall_report(line: String, ms: Option<f64>) {
    if enabled() {
        note(
            ms.unwrap_or(0.0),
            format!("ui-stall: webview {}", clean(line, REPORT_MAX)),
        );
    }
}

/// Whether the page should record its half (`WZRD_STALLWATCH`).
#[tauri::command(async)]
pub fn ui_stall_enabled() -> bool {
    enabled()
}

/// The main thread's last [`RECENT`], in words, for a freeze mark.
fn recent_shell() -> String {
    if !enabled() {
        return "recorder off (WZRD_STALLWATCH=0)".into();
    }
    let ago = |at: Instant| at.elapsed().as_secs_f64();
    let pings = PINGS.lock().unwrap_or_else(|e| e.into_inner());
    let recent = pings.iter().filter(|(at, _)| at.elapsed() <= RECENT);
    let main = match recent.max_by_key(|(_, latency)| *latency) {
        Some((at, latency)) => format!(
            "main thread's slowest answer {:.0} ms ({:.0} s ago)",
            ms(*latency),
            ago(*at)
        ),
        None => "main thread not measured yet".into(),
    };
    drop(pings);
    let t = trace();
    let recent = t
        .slow
        .iter()
        .filter(|(_, ended, _)| ended.elapsed() <= RECENT);
    let command = match recent.max_by_key(|(_, _, took)| *took) {
        Some((name, ended, took)) => format!(
            "slowest command {name} {:.1} ms ({:.0} s ago)",
            ms(*took),
            ago(*ended)
        ),
        None => "no command held it 1 ms".into(),
    };
    let running = match &t.running {
        Some((name, started)) => format!("; in {name} for {:.0} ms now", ms(started.elapsed())),
        None => String::new(),
    };
    format!("{main}; {command}{running}")
}

/// The operator saw a freeze and said so (the top bar's Lag button). One line
/// that is never rate-limited: the page's last seconds (frames, presses, calls)
/// and this side's. `scripts/ui_stalls.py` reads these first.
#[tauri::command(async)]
pub fn ui_freeze_mark(page: String) {
    log::warn!(
        "ui-stall: MARK the operator saw a freeze. page: {} | shell: {}",
        clean(page, MARK_MAX),
        recent_shell()
    );
}
