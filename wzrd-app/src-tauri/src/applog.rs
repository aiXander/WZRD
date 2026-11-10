//! The app's persisted log (operator-ui.md "logs"): every line the Debug log
//! gets (info and louder; the GPU stack at warn and louder), timestamped, in
//! `~/WZRD/logs/wzrd-<YYYY-MM-DD>.log`, plus every panic on any thread with
//! its thread name and a backtrace. A gig night used to leave no evidence: the
//! webview keeps 2,000 lines and stderr goes nowhere in a Finder launch.
//!
//! - One file per launch date (local time), named once at launch and appended
//!   across launches that day; a session running past midnight keeps its file.
//! - A file stops growing at [`MAX_BYTES`] (one notice line says so); the
//!   newest [`KEEP`] files are kept, older ones are deleted at launch.
//! - Writes go straight to the file (no buffer to lose in a crash); at Info
//!   rates that is a few page-cache writes a second.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Log files kept (one per day the app ran).
const KEEP: usize = 10;
/// A day's file stops growing here.
const MAX_BYTES: u64 = 50 * 1024 * 1024;

pub struct LogFile {
    inner: Mutex<Option<Sink>>,
    path: PathBuf,
}

struct Sink {
    file: File,
    written: u64,
    capped: bool,
}

impl LogFile {
    /// Open today's file under `~/WZRD/logs` and prune old ones. `None` (with
    /// a line on stderr) when the folder can't be made: the app runs without.
    pub fn open() -> Option<Self> {
        let dir = dirs_home()?.join("WZRD").join("logs");
        if let Err(e) = std::fs::create_dir_all(&dir) {
            eprintln!("[wzrd] no log file: creating {}: {e}", dir.display());
            return None;
        }
        let path = dir.join(format!("wzrd-{}.log", local_date()));
        let file = match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("[wzrd] no log file: opening {}: {e}", path.display());
                return None;
            }
        };
        let written = file.metadata().map_or(0, |m| m.len());
        prune(&dir, &path);
        let log = Self { inner: Mutex::new(Some(Sink { file, written, capped: false })), path };
        log.line("INFO", "applog", &format!("── WZRD {} launched (pid {}) ──", env!("CARGO_PKG_VERSION"), std::process::id()));
        Some(log)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one line: `HH:MM:SS.mmm LEVEL target: message`.
    pub fn line(&self, level: &str, target: &str, message: &str) {
        let Ok(mut guard) = self.inner.lock() else { return };
        let Some(sink) = guard.as_mut() else { return };
        if sink.capped {
            return;
        }
        let text = format!("{} {level:<5} {target}: {message}\n", local_time());
        if sink.written + text.len() as u64 > MAX_BYTES {
            sink.capped = true;
            let _ = sink.file.write_all(b"--- log file reached its size cap; nothing more is written today ---\n");
            return;
        }
        if sink.file.write_all(text.as_bytes()).is_ok() {
            sink.written += text.len() as u64;
        }
    }
}

/// Delete all but the newest [`KEEP`] `wzrd-*.log` files in `dir` (never `keep`).
fn prune(dir: &Path, keep: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut logs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("wzrd-") && n.ends_with(".log"))
        })
        .collect();
    // Dated names sort by age.
    logs.sort();
    let excess = logs.len().saturating_sub(KEEP);
    for old in logs.into_iter().take(excess).filter(|p| p != keep) {
        let _ = std::fs::remove_file(old);
    }
}

/// Log every panic (any thread) with its thread name, location and a
/// backtrace before the default hook prints it to stderr. A caught panic
/// (the render thread's `catch_unwind`) passes through here too.
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("<unnamed>");
        let message = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "<non-string panic payload>".into());
        let location = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        let backtrace = std::backtrace::Backtrace::force_capture();
        log::error!("PANIC on thread {name:?} at {location}: {message}\n{backtrace}");
        previous(info);
    }));
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from).filter(|p| p.is_absolute())
}

/// Local wall time broken down (libc `localtime_r`; UTC where unavailable).
fn local_tm() -> (i32, u32, u32, u32, u32, u32, u32) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let ms = now.subsec_millis();
    #[cfg(unix)]
    {
        let secs = now.as_secs() as libc::time_t;
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        // SAFETY: both pointers are valid for the call; tm is plain data.
        if !unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
            return (
                tm.tm_year + 1900,
                (tm.tm_mon + 1) as u32,
                tm.tm_mday as u32,
                tm.tm_hour as u32,
                tm.tm_min as u32,
                tm.tm_sec as u32,
                ms,
            );
        }
    }
    // UTC from days since the epoch (Howard Hinnant's civil_from_days).
    let secs = now.as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = (yoe + era * 400 + i64::from(m <= 2)) as i32;
    (y, m, d, (rem / 3600) as u32, (rem % 3600 / 60) as u32, (rem % 60) as u32, ms)
}

fn local_date() -> String {
    let (y, m, d, ..) = local_tm();
    format!("{y:04}-{m:02}-{d:02}")
}

fn local_time() -> String {
    let (_, _, _, h, mi, s, ms) = local_tm();
    format!("{h:02}:{mi:02}:{s:02}.{ms:03}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prune_keeps_the_newest_ten() {
        let dir = std::env::temp_dir().join(format!("wzrd-applog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for day in 1..=13 {
            std::fs::write(dir.join(format!("wzrd-2026-11-{day:02}.log")), "x").unwrap();
        }
        std::fs::write(dir.join("other.txt"), "x").unwrap();
        prune(&dir, &dir.join("wzrd-2026-11-13.log"));
        let mut left: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left.len(), 11, "{left:?}");
        assert_eq!(left[0], "other.txt");
        assert_eq!(left[1], "wzrd-2026-11-04.log");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn date_is_iso() {
        let d = local_date();
        assert_eq!(d.len(), 10);
        assert_eq!(&d[4..5], "-");
    }
}
