//! The one effect library every show opens: `~/WZRD/effects` (`WZRD_EFFECTS_ROOT`
//! moves it). Shaders, thumbnails, saved defaults and the picker's groups
//! (`library.json`) all live there, so the Effects tab reads the same in every
//! project, and the engine gets it as its effects dir (`Cli::effects`).
//!
//! `prepare` fills it before each boot, adding only what it has never seen:
//! - from `library/effects/` in the repo: what a new WZRD version ships;
//! - from the opening show's own `effects/`: shaders only that show has, so its
//!   layers keep working. A same-named copy is ignored: the library wins.
//!
//! `.seeded.json` remembers every name it has added, so an effect the operator
//! deleted stays deleted. Nothing here writes to a show's folder.
//!
//! A show whose `effects/` holds a `.local` file keeps its own folder instead.
//! That is for test scenes (`fixture_projects.py`, `render-core/examples`), which
//! must not depend on, or add to, the operator's library.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const LOCAL_MARKER: &str = ".local";
const MANIFEST: &str = ".seeded.json";
const GROUPS: &str = "library.json";

fn home() -> PathBuf {
    match std::env::var("WZRD_EFFECTS_ROOT") {
        Ok(p) if !p.is_empty() => crate::hub::expand_home(&p),
        _ => crate::hub::expand_home("~/WZRD/effects"),
    }
}

fn own_effects(scene_path: &Path) -> Option<PathBuf> {
    scene_path.parent().map(|p| p.join("effects"))
}

/// Where this scene's effects live.
pub fn dir_for(scene_path: &Path) -> PathBuf {
    match own_effects(scene_path) {
        Some(own) if own.join(LOCAL_MARKER).exists() => own,
        _ => home(),
    }
}

/// The show plays its own `effects/` (a `.local` marker). Otherwise that folder is
/// read once, as a seed for the shared library, so autosave and Save-as leave it out.
pub fn plays_own(scene_path: &Path) -> bool {
    own_effects(scene_path).is_some_and(|own| own.join(LOCAL_MARKER).exists())
}

/// `dir_for`, with the shared library brought up to date first.
pub fn prepare(scene_path: &Path) -> PathBuf {
    let dir = dir_for(scene_path);
    if own_effects(scene_path).as_ref() != Some(&dir) {
        let shipped = crate::hub::repo_dir().join("library/effects");
        if let Err(e) = fill(&dir, &shipped, own_effects(scene_path).as_deref()) {
            log::warn!("effect library {}: {e}", dir.display());
        }
    }
    dir
}

fn fill(home: &Path, shipped: &Path, own: Option<&Path>) -> std::io::Result<()> {
    std::fs::create_dir_all(home)?;
    let manifest = home.join(MANIFEST);
    let mut known: BTreeSet<String> = std::fs::read_to_string(&manifest)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let before = known.len();
    for source in std::iter::once(shipped).chain(own) {
        let Ok(entries) = std::fs::read_dir(source) else { continue };
        for entry in entries.flatten() {
            let from = entry.path();
            let Some(name) = entry.file_name().to_str().map(str::to_string) else { continue };
            if !from.join("shader.wgsl").is_file() || !known.insert(name.clone()) {
                continue;
            }
            let to = home.join(&name);
            if !to.exists() {
                copy_dir(&from, &to)?;
            }
        }
    }
    if !home.join(GROUPS).exists() && shipped.join(GROUPS).is_file() {
        std::fs::copy(shipped.join(GROUPS), home.join(GROUPS))?;
    }
    if known.len() != before {
        std::fs::write(&manifest, serde_json::to_string_pretty(&known)?)?;
    }
    Ok(())
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("wzrd_effects_home_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn effect(dir: &Path, name: &str, source: &str) {
        std::fs::create_dir_all(dir.join(name)).unwrap();
        std::fs::write(dir.join(name).join("shader.wgsl"), source).unwrap();
    }

    fn source(dir: &Path, name: &str) -> Option<String> {
        std::fs::read_to_string(dir.join(name).join("shader.wgsl")).ok()
    }

    #[test]
    fn fills_only_what_it_has_never_seen() {
        let tmp = temp("fill");
        let (home, shipped, show) = (tmp.join("home"), tmp.join("shipped"), tmp.join("show"));
        effect(&shipped, "glyphs", "shipped");
        std::fs::write(shipped.join(GROUPS), r#"{"groups":[]}"#).unwrap();
        effect(&show, "phoenix", "only in this show");
        effect(&show, "glyphs", "the show's old copy");

        fill(&home, &shipped, Some(&show)).unwrap();
        assert_eq!(source(&home, "glyphs").as_deref(), Some("shipped"), "the library beats a show's copy");
        assert_eq!(source(&home, "phoenix").as_deref(), Some("only in this show"));
        assert!(home.join(GROUPS).is_file());

        // The operator's edits survive, deletes stay deleted, a new shipped effect still arrives.
        std::fs::write(home.join("glyphs/shader.wgsl"), "edited").unwrap();
        std::fs::write(home.join(GROUPS), "mine").unwrap();
        std::fs::remove_dir_all(home.join("phoenix")).unwrap();
        effect(&shipped, "streak", "shipped later");
        fill(&home, &shipped, Some(&show)).unwrap();
        assert_eq!(source(&home, "glyphs").as_deref(), Some("edited"));
        assert_eq!(std::fs::read_to_string(home.join(GROUPS)).unwrap(), "mine");
        assert_eq!(source(&home, "phoenix"), None);
        assert_eq!(source(&home, "streak").as_deref(), Some("shipped later"));
    }

    #[test]
    fn a_marked_scene_keeps_its_own_folder() {
        let tmp = temp("marker");
        let scene = tmp.join("scene.json");
        let own = tmp.join("effects");
        std::fs::create_dir_all(&own).unwrap();
        assert_ne!(dir_for(&scene), own);
        assert!(!plays_own(&scene));
        std::fs::write(own.join(LOCAL_MARKER), "").unwrap();
        assert_eq!(dir_for(&scene), own);
        assert!(plays_own(&scene));
        assert_eq!(prepare(&scene), own);
    }
}
