//! Brightness + warmth curves of clips, for the `clip.energy` driver:
//! one layer's dial follows what another target's clip is showing.
//!
//! A curve is scanned once per file on a background thread (from the frames'
//! BC blocks' endpoint colours, no GPU, no texture) and cached for the process.
//! Reading it is a table lookup at the source layer's playhead, so it can't
//! drift from what that layer shows, costs nothing per frame, and keeps
//! working while the source layer is muted (a muted clip doesn't decode).
//! The value is 0 until the scan lands.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{bail, Result};

use crate::video::{decode_frame, read_at, read_clip_info, BlockFormat};

/// What a `clip.energy` driver reads off the curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipFeature {
    /// Overall brightness, 0..1, normalized to this clip's own peak: any clip
    /// sweeps the whole range, dim or bright.
    Level,
    /// How red the light is, 0..1: 1 = embers, 0 = gold, white or anything
    /// else with real green in it.
    Warmth,
}

impl ClipFeature {
    pub const NAMES: &'static str = "level | warmth";

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "level" => Some(Self::Level),
            "warmth" => Some(Self::Warmth),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Level => "level",
            Self::Warmth => "warmth",
        }
    }
}

/// Above this many frames the scan samples every Nth, which bounds a long
/// clip's scan time and its table.
const MAX_SAMPLES: usize = 1800;
/// Blocks sampled per frame: every Nth, both ways. Means converge long before
/// every block is read.
const BLOCK_STRIDE: usize = 4;
/// The level curve's peak: this quantile, so one flash frame can't flatten
/// the rest of the clip.
const PEAK_QUANTILE: f64 = 0.97;
/// Compresses linear light toward how bright it looks: most of a frame's mean
/// sits far below its peak.
const LEVEL_GAMMA: f32 = 0.6;

/// A scanned clip.
#[derive(Debug)]
struct Curve {
    level: Vec<f32>,
    warmth: Vec<f32>,
    /// Clip seconds between two table entries.
    step_sec: f64,
    /// Clip length. A full-clip loop's playhead keeps counting past it.
    duration_sec: f64,
}

impl Curve {
    fn at(&self, feature: ClipFeature, playhead_sec: f64) -> f32 {
        let t = match feature {
            ClipFeature::Level => &self.level,
            ClipFeature::Warmth => &self.warmth,
        };
        let Some(last) = t.len().checked_sub(1) else { return 0.0 };
        let x = playhead_sec.rem_euclid(self.duration_sec) / self.step_sec;
        let i = (x as usize).min(last);
        let j = (i + 1).min(last);
        let f = (x - i as f64).clamp(0.0, 1.0) as f32;
        t[i] + (t[j] - t[i]) * f
    }
}

/// One file's curve, filled in by its scan thread.
#[derive(Debug, Default)]
pub struct ClipEnvelope {
    curve: OnceLock<Curve>,
}

impl ClipEnvelope {
    /// `feature` at `playhead_sec` of the clip; 0 until the scan lands, or if
    /// the file can't be scanned (a still, an unsupported codec).
    pub fn at(&self, feature: ClipFeature, playhead_sec: f64) -> f32 {
        self.curve.get().map_or(0.0, |c| c.at(feature, playhead_sec))
    }

    #[cfg(test)]
    pub fn is_ready(&self) -> bool {
        self.curve.get().is_some()
    }
}

/// The curve for `path`: cached, or a new one whose scan starts now. Never
/// blocks. An edited file (other size or mtime) scans again.
pub fn envelope_for(path: &Path) -> Arc<ClipEnvelope> {
    type Key = (PathBuf, u64, Option<std::time::SystemTime>);
    static CACHE: OnceLock<Mutex<HashMap<Key, Arc<ClipEnvelope>>>> = OnceLock::new();
    let meta = std::fs::metadata(path).ok();
    let key = (
        path.to_path_buf(),
        meta.as_ref().map_or(0, |m| m.len()),
        meta.as_ref().and_then(|m| m.modified().ok()),
    );
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(found) = cache.get(&key) {
        return Arc::clone(found);
    }
    let envelope = Arc::new(ClipEnvelope::default());
    cache.insert(key, Arc::clone(&envelope));
    let (worker, file) = (Arc::clone(&envelope), path.to_path_buf());
    let spawned = std::thread::Builder::new()
        .name("clip-envelope".into())
        .spawn(move || match scan(&file) {
            Ok(curve) => {
                log::info!("clip envelope: {} scanned ({} samples)", file.display(), curve.level.len());
                let _ = worker.curve.set(curve);
            }
            Err(e) => log::warn!("clip envelope: {}: {e:#}", file.display()),
        });
    if let Err(e) = spawned {
        log::warn!("clip envelope: spawning the scan: {e}");
    }
    envelope
}

fn scan(path: &Path) -> Result<Curve> {
    let mut file = File::open(path)?;
    let info = read_clip_info(&mut file)?;
    if info.samples.is_empty() || info.width < 4 || info.height < 4 {
        bail!("clip has no frames");
    }
    let stride = info.samples.len().div_ceil(MAX_SAMPLES).max(1);
    let (mut raw, mut blocks) = (Vec::new(), Vec::new());
    let mut means: Vec<[f32; 3]> = Vec::with_capacity(info.samples.len() / stride + 1);
    for s in info.samples.iter().step_by(stride) {
        raw.resize(s.size as usize, 0);
        read_at(&file, s.offset, &mut raw)?;
        let format = decode_frame(&info, &raw, &mut blocks)?;
        means.push(mean_linear(&blocks, format, info.source_blocks_wide() as usize));
    }
    Ok(curve_from_means(&means, stride as f64 / info.fps().max(1e-3), info.duration_sec().max(1e-3)))
}

fn curve_from_means(means: &[[f32; 3]], step_sec: f64, duration_sec: f64) -> Curve {
    // A short box takes out the frame-to-frame flicker a fast clip has in its
    // mean; a dial following it would read that as jitter.
    let smooth: Vec<[f32; 3]> = (0..means.len())
        .map(|i| {
            let window = &means[i.saturating_sub(2)..(i + 3).min(means.len())];
            let mut sum = [0.0; 3];
            for m in window {
                for c in 0..3 {
                    sum[c] += m[c];
                }
            }
            sum.map(|v| v / window.len() as f32)
        })
        .collect();
    let luma: Vec<f32> = smooth.iter().map(|m| 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]).collect();
    let mut sorted = luma.clone();
    sorted.sort_by(f32::total_cmp);
    let peak = sorted[((sorted.len() - 1) as f64 * PEAK_QUANTILE) as usize];
    let level = luma
        .iter()
        .map(|l| if peak > 1e-4 { (l / peak).clamp(0.0, 1.0).powf(LEVEL_GAMMA) } else { 0.0 })
        .collect();
    let warmth = smooth
        .iter()
        .map(|m| {
            let x = ((m[1] / m[0].max(0.002) - 0.12) / (0.40 - 0.12)).clamp(0.0, 1.0);
            1.0 - x * x * (3.0 - 2.0 * x)
        })
        .collect();
    Curve { level, warmth, step_sec, duration_sec }
}

/// Mean linear RGB of a frame's BC blocks, from each sampled block's two
/// colour endpoints (its texels are mixes of them).
fn mean_linear(blocks: &[u8], format: BlockFormat, blocks_wide: usize) -> [f32; 3] {
    let size = format.block_bytes() as usize;
    let row_bytes = blocks_wide * size;
    if row_bytes == 0 {
        return [0.0; 3];
    }
    let mut sum = [0.0f64; 3];
    let mut count = 0u32;
    for row in blocks.chunks_exact(row_bytes).step_by(BLOCK_STRIDE) {
        for block in row.chunks_exact(size).step_by(BLOCK_STRIDE) {
            let [a, b] = block_endpoints(block, format);
            for c in 0..3 {
                sum[c] += ((srgb_to_linear(a[c]) + srgb_to_linear(b[c])) * 0.5) as f64;
            }
            count += 1;
        }
    }
    sum.map(|v| (v / count.max(1) as f64) as f32)
}

/// A block's two endpoints as sRGB-encoded colour.
fn block_endpoints(block: &[u8], format: BlockFormat) -> [[f32; 3]; 2] {
    let colour = |at: usize| {
        let v = u16::from_le_bytes([block[at], block[at + 1]]);
        [
            ((v >> 11) & 31) as f32 / 31.0,
            ((v >> 5) & 63) as f32 / 63.0,
            (v & 31) as f32 / 31.0,
        ]
    };
    match format {
        BlockFormat::Bc1 => [colour(0), colour(2)],
        BlockFormat::Bc3 => [colour(8), colour(10)],
        BlockFormat::Bc3YCoCg => {
            // Same maths as `sample_image`: rgba = (Co, Cg, scale, Y), with Y
            // in the alpha endpoints.
            let ycocg = |y: u8, c: [f32; 3]| {
                let y = y as f32 / 255.0;
                let scale = c[2] * (255.0 / 8.0) + 1.0;
                let mid = 0.5 * 256.0 / 255.0;
                let (co, cg) = ((c[0] - mid) / scale, (c[1] - mid) / scale);
                [y + co - cg, y + cg, y - co - cg].map(|v| v.clamp(0.0, 1.0))
            };
            [ycocg(block[0], colour(8)), ycocg(block[1], colour(10))]
        }
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
    }

    /// Plain HAP and HAP Q carry the same footage in different block layouts,
    /// so a wrong offset or wrong YCoCg maths in either shows up as the two
    /// curves disagreeing.
    #[test]
    fn hap_and_hap_q_read_the_same_light_from_the_same_footage() {
        let (a, q) = (scan(&fixture("hap.mov")).unwrap(), scan(&fixture("hap_q.mov")).unwrap());
        assert_eq!(a.level.len(), q.level.len());
        assert!(a.level.iter().any(|&l| l > 0.5), "not vacuous: the fixture has light in it");
        for (i, (x, y)) in a.level.iter().zip(&q.level).enumerate() {
            assert!((x - y).abs() < 0.12, "level at sample {i}: {x} vs {y}");
        }
        for (i, (x, y)) in a.warmth.iter().zip(&q.warmth).enumerate() {
            assert!((x - y).abs() < 0.25, "warmth at sample {i}: {x} vs {y}");
        }
    }

    #[test]
    fn level_tops_out_on_the_clips_own_peak_and_warmth_tells_red_from_gold() {
        let (dim_red, dim_gold) = ([0.04, 0.002, 0.0], [0.04, 0.02, 0.004]);
        let mut means = vec![[0.0; 3]; 5];
        means.extend([dim_red; 5]);
        means.extend([dim_gold; 6]);
        let curve = curve_from_means(&means, 0.5, 8.0);
        assert_eq!(curve.at(ClipFeature::Level, 0.0), 0.0, "black is 0");
        assert!(curve.at(ClipFeature::Level, 7.5) > 0.95, "a dim clip still reaches the top");
        assert!(curve.at(ClipFeature::Warmth, 3.5) > 0.9, "red");
        assert!(curve.at(ClipFeature::Warmth, 6.5) < 0.1, "gold");
        // Between samples it interpolates.
        let (lo, hi) = (curve.at(ClipFeature::Level, 2.0), curve.at(ClipFeature::Level, 2.5));
        let mid = curve.at(ClipFeature::Level, 2.25);
        assert!(lo < mid && mid < hi, "{lo} {mid} {hi}");
    }

    /// A DXV's stored rows are wider than it shows: read at its width instead
    /// of its stride, every row after the first would be misaligned.
    #[test]
    fn a_dxv_with_a_wide_stride_reads_real_light() {
        let curve = scan(&fixture("dxv.mov")).unwrap();
        assert_eq!(curve.level.len(), 8);
        assert!(curve.level.iter().any(|&l| l > 0.5), "not vacuous: the fixture has light in it");
    }

    #[test]
    fn a_file_that_isnt_a_clip_reads_zero() {
        let envelope = envelope_for(&fixture("does_not_exist.mov"));
        assert_eq!(envelope.at(ClipFeature::Level, 1.0), 0.0);
    }
}
