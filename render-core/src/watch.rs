//! File watcher — agent + author hot-reload surface (D13, D15, §6.5–6.6).
//!
//! Watches the scene file's parent directory plus (optionally) a project-
//! local effects directory. Pushes a single "something changed" signal up
//! to the main loop, which decides whether to reload the scene, rescan the
//! effects registry, or both. Editor save patterns (write-then-rename, atomic
//! temp swaps) generate event bursts — we debounce by collapsing all events
//! received before the next frame.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeKind {
    Scene,
    Effects,
    /// `<show>/conditioning/maps.json`: the surface maps (`crate::surface`).
    Surface,
}

pub struct SceneWatcher {
    #[allow(dead_code)]
    watcher: RecommendedWatcher,
    rx: Receiver<notify::Result<Event>>,
    scene_target: PathBuf,
    effects_root: Option<PathBuf>,
    /// `<scene dir>/conditioning/`, watched (non-recursively) once it exists: the
    /// hub writes `maps.json` there last, after the maps.
    conditioning_dir: PathBuf,
    conditioning_watched: bool,
    last_dispatched: Option<Instant>,
    /// Kinds seen inside the 50 ms window after a dispatch, (scene, effects,
    /// surface): held for the next poll past it, never dropped (a `maps.json`
    /// rewrite right after a scene save has no other trigger).
    held: (bool, bool, bool),
}

impl SceneWatcher {
    pub fn new(scene_path: &Path, effects_root: Option<&Path>) -> Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut watcher = notify::recommended_watcher(move |res| {
            let _ = tx.send(res);
        })
        .context("creating file watcher")?;

        // Watch the scene's parent dir non-recursively (catches editor-rename
        // save patterns that drop the original inode).
        let parent = scene_path
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."));
        watcher
            .watch(&parent, RecursiveMode::NonRecursive)
            .with_context(|| format!("watching {}", parent.display()))?;

        // Watch the effects dir recursively if it exists — captures both
        // shader.wgsl edits and descriptor.json edits.
        if let Some(dir) = effects_root {
            if dir.exists() {
                watcher
                    .watch(dir, RecursiveMode::Recursive)
                    .with_context(|| format!("watching {}", dir.display()))?;
            }
        }

        let conditioning_dir = parent.join(crate::surface::FOLDER);
        let mut this = Self {
            watcher,
            rx,
            scene_target: scene_path.to_path_buf(),
            effects_root: effects_root.map(Path::to_path_buf),
            conditioning_dir,
            conditioning_watched: false,
            last_dispatched: None,
            held: (false, false, false),
        };
        this.watch_conditioning();
        Ok(this)
    }

    /// Start watching the conditioning folder if it exists now. True when it does.
    fn watch_conditioning(&mut self) -> bool {
        if !self.conditioning_watched && self.conditioning_dir.is_dir() {
            match self.watcher.watch(&self.conditioning_dir, RecursiveMode::NonRecursive) {
                Ok(()) => self.conditioning_watched = true,
                Err(e) => log::warn!("watching {}: {e}", self.conditioning_dir.display()),
            }
        }
        self.conditioning_watched
    }

    fn is_index(&self, p: &Path) -> bool {
        p.file_name().is_some_and(|n| n == crate::surface::INDEX_FILE)
            && p.parent().is_some_and(|d| path_inside(d, &self.conditioning_dir) && path_inside(&self.conditioning_dir, d))
    }

    /// Drain pending events. Returns the set of change kinds detected since
    /// last call. Empty Vec = no change. Sub-50ms event bursts collapse: what
    /// arrives inside the window is dispatched on the first poll after it.
    pub fn poll(&mut self) -> Vec<ChangeKind> {
        let (mut hit_scene, mut hit_effects, mut hit_surface) = std::mem::take(&mut self.held);
        loop {
            match self.rx.try_recv() {
                Ok(Ok(event)) => {
                    if !event_kind_relevant(&event.kind) {
                        continue;
                    }
                    for p in &event.paths {
                        if path_matches(p, &self.scene_target) {
                            hit_scene = true;
                        }
                        if self.is_index(p) {
                            hit_surface = true;
                        } else if !self.conditioning_watched
                            && p.file_name().is_some_and(|n| n == crate::surface::FOLDER)
                            && self.watch_conditioning()
                        {
                            // The folder just appeared: its index may be in it already.
                            hit_surface = true;
                        }
                        if let Some(root) = &self.effects_root {
                            if path_inside(p, root) {
                                hit_effects = true;
                            }
                        }
                    }
                }
                Ok(Err(_)) => {}
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }
        if !hit_scene && !hit_effects && !hit_surface {
            return Vec::new();
        }
        let now = Instant::now();
        if let Some(prev) = self.last_dispatched {
            if now.duration_since(prev) < Duration::from_millis(50) {
                self.held = (hit_scene, hit_effects, hit_surface);
                return Vec::new();
            }
        }
        self.last_dispatched = Some(now);
        let mut out = Vec::with_capacity(2);
        if hit_scene {
            out.push(ChangeKind::Scene);
        }
        if hit_effects {
            out.push(ChangeKind::Effects);
        }
        if hit_surface {
            out.push(ChangeKind::Surface);
        }
        out
    }
}

fn event_kind_relevant(kind: &EventKind) -> bool {
    matches!(
        kind,
        EventKind::Modify(_) | EventKind::Create(_) | EventKind::Remove(_)
    )
}

fn path_matches(path: &Path, target: &Path) -> bool {
    if path == target {
        return true;
    }
    match (path.file_name(), target.file_name()) {
        (Some(a), Some(b)) => a == b && path.parent() == target.parent(),
        _ => false,
    }
}

fn path_inside(path: &Path, root: &Path) -> bool {
    let canon_path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let canon_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    canon_path.starts_with(canon_root)
}
