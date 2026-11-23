//! Show-file helpers every shell module shares: the atomic write (temp +
//! rename, so a crash never leaves half a file and the engine's watcher sees
//! one complete file), JSON reads, folder copies, timestamps, and the walk over
//! every `"clip"` string in a scene-shaped document.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

/// The engine's design-leg draft, relative to the show (render-engine.md §2.6).
pub const DESIGN_DRAFT: &str = ".wzrd/design.scene.json";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Replace `path` with `bytes` through a temp file beside it. Each write gets
/// its own temp name, so two writers never share one. The parent must exist.
pub fn write_atomic(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), String> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}-{seq}.tmp", std::process::id()));
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("replacing {}: {e}", path.display())
    })
}

/// `write_atomic` of pretty-printed JSON.
pub fn write_json_atomic(path: &Path, doc: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(doc).map_err(|e| e.to_string())?;
    write_atomic(path, text)
}

/// The file parsed as JSON; `None` when it is missing or doesn't parse.
pub fn read_json(path: &Path) -> Option<Value> {
    std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok())
}

/// Copy the folder `from` into `to` (created), files and subfolders alike.
pub fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)?.flatten() {
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if src.is_dir() {
            copy_dir(&src, &dst)?;
        } else {
            std::fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

/// `read_json`, kept only when it is an object.
pub fn read_json_object(path: &Path) -> Option<Value> {
    read_json(path).filter(Value::is_object)
}

pub fn to_ms(t: SystemTime) -> Option<u64> {
    t.duration_since(UNIX_EPOCH).ok().map(|d| d.as_millis() as u64)
}

pub fn now_ms() -> u64 {
    to_ms(SystemTime::now()).unwrap_or(0)
}

/// The file's mtime in ms since the epoch.
pub fn mtime_ms(path: &Path) -> Option<u64> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok().and_then(to_ms)
}

/// Visit every string under a `"clip"` key; `f` returns a replacement. Returns
/// how many it replaced.
pub fn map_clips(v: &mut Value, f: &mut dyn FnMut(&str) -> Option<String>) -> usize {
    match v {
        Value::Object(m) => {
            let mut n = 0;
            for (k, x) in m.iter_mut() {
                if let (true, Value::String(s)) = (k == "clip", &mut *x) {
                    if let Some(new) = f(s) {
                        *s = new;
                        n += 1;
                    }
                } else {
                    n += map_clips(x, f);
                }
            }
            n
        }
        Value::Array(a) => a.iter_mut().map(|x| map_clips(x, f)).sum(),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_writes_replace_and_leave_no_temp() {
        let dir = std::env::temp_dir().join(format!("wzrd-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.json");
        write_json_atomic(&p, &serde_json::json!({"v": 1})).unwrap();
        write_json_atomic(&p, &serde_json::json!({"v": 2})).unwrap();
        assert_eq!(read_json_object(&p), Some(serde_json::json!({"v": 2})));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temp file left");
        assert!(write_atomic(&dir.join("missing/a.json"), "x").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
