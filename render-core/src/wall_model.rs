//! The dials of the wall model (`shaders/wall_model.wgsl`, the physics itself): the
//! numbers a show calibrates, how they reach a shader, and `<show>/wall_model.json`.
//! Map: `docs/reference/wall-model.md`.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

pub const WALL_MODEL_WGSL: &str = include_str!("shaders/wall_model.wgsl");

/// The per-show file: `{ "schema": 1, "calibration": { … } }`.
pub const CALIBRATION_FILE: &str = "wall_model.json";

/// The room term with no dark photo: a lit photo sits stops above the wall at night
/// (kasbah's dark surface is 20-33× dimmer in linear light).
pub const DARK_FROM_LIT: f32 = 1.0 / 20.0;

/// The wall's mean linear luminance (the albedo reference) before a lit photo
/// is loaded: mid grey.
pub const DEFAULT_WALL_LUMA: f32 = 0.18;
/// [`Calibration::albedo_max`]'s default.
pub const DEFAULT_ALBEDO_MAX: f32 = 2.5;
/// [`Calibration::reflectance_contrast`]'s default.
pub const DEFAULT_REFLECTANCE_CONTRAST: f32 = 1.2;
// The three are mirrored by `scripts/fx_still.py` `WALL_DEFAULT` — keep in step.

/// Every number the model assumes. None has been measured yet: the defaults are
/// estimates, to be fitted from photos of the wall under known light.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Calibration {
    /// Projector brightness: full white on a typical patch vs a viewer's adapted white.
    pub projector_gain: f32,
    /// How bright the unlit wall is at show time: scales the dark photo (0 = pitch dark).
    pub room_level: f32,
    /// The viewer's (or a camera's) overall adaptation.
    pub exposure: f32,
    /// Cap on how much brighter than a typical patch any patch can return light.
    pub albedo_max: f32,
    /// Signal to light: 0 = the sRGB curve (what the engine sends), else a power law.
    pub projector_gamma: f32,
    /// The lamp's colour: per-channel output at full signal.
    pub projector_white: [f32; 3],
    /// Light a projector leaks at black, as a fraction of white (0.001 = 1000:1).
    pub black_level: f32,
    /// Exponent on the albedo's luminance (hue kept): >1 widens the gap between materials,
    /// undoing a daylight photo's compression. Default 1.2, nudged from 1 by the first
    /// real wall (fey, 2026-11-05: its brick and foliage fit ~1.4).
    pub reflectance_contrast: f32,
    /// Correction of a region's albedo, by id or label: what a photo can't show, such
    /// as glass (0) or a glossy roof. Up to 1: the reflectance photo is 8-bit.
    pub region_gain: BTreeMap<String, RegionGain>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum RegionGain {
    All(f32),
    Rgb([f32; 3]),
}

impl RegionGain {
    fn rgb(&self) -> [f32; 3] {
        match *self {
            Self::All(g) => [g; 3],
            Self::Rgb(c) => c,
        }
    }
}

impl Default for Calibration {
    fn default() -> Self {
        Self {
            projector_gain: 1.0,
            room_level: 0.25,
            exposure: 1.0,
            albedo_max: DEFAULT_ALBEDO_MAX,
            projector_gamma: 0.0,
            projector_white: [1.0; 3],
            black_level: 0.001,
            reflectance_contrast: DEFAULT_REFLECTANCE_CONTRAST,
            region_gain: BTreeMap::new(),
        }
    }
}

impl Calibration {
    /// From JSON, refusing unknown keys and values the physics can't take.
    pub fn from_value(value: serde_json::Value) -> Result<Self> {
        let cal: Self = serde_json::from_value(value).context("calibration")?;
        cal.check()?;
        Ok(cal)
    }

    fn check(&self) -> Result<()> {
        let [r, g, b] = self.projector_white;
        for (name, v) in [
            ("projector_gain", self.projector_gain),
            ("room_level", self.room_level),
            ("exposure", self.exposure),
            ("albedo_max", self.albedo_max),
            ("projector_gamma", self.projector_gamma),
            ("projector_white", r.min(g).min(b)),
            ("black_level", self.black_level),
            ("reflectance_contrast", self.reflectance_contrast),
        ] {
            if !v.is_finite() || v < 0.0 {
                bail!("calibration: {name} can't be negative (got {v})");
            }
        }
        Ok(())
    }

    /// `<show>/wall_model.json`, or the defaults when there is none. A broken file is
    /// an error: quietly showing a wall with other numbers is worse.
    pub fn load_for_show(dir: &Path) -> Result<Self> {
        let path = dir.join(CALIBRATION_FILE);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let file: serde_json::Value =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        Self::from_value(file.get("calibration").cloned().unwrap_or_else(|| serde_json::json!({})))
            .with_context(|| path.display().to_string())
    }

    pub fn dials(&self) -> WallDials {
        let [r, g, b] = self.projector_white;
        let gain = self.projector_gain;
        WallDials {
            projector: [r * gain, g * gain, b * gain, self.exposure],
            levels: [self.black_level, self.albedo_max, self.reflectance_contrast, self.projector_gamma],
        }
    }

    /// `region_gain` baked into the reflectance photo (tightly packed sRGB RGBA8).
    /// Returns the names it couldn't find among *masks*. Baked, not a shader input,
    /// so a resting wall costs nothing and the shader stays one texture read.
    pub fn bake_region_gain(&self, rgba: &mut [u8], width: u32, height: u32, masks: &[RegionMask]) -> Vec<String> {
        let mut missing = Vec::new();
        for (name, gain) in &self.region_gain {
            let Some(region) = masks.iter().find(|m| m.id == name || m.label == Some(name)) else {
                missing.push(name.clone());
                continue;
            };
            let gain = gain.rgb();
            let (w, h) = (width as usize, height as usize);
            for y in 0..h {
                let my = y * region.height / h;
                for x in 0..w {
                    let weight = region.mask[my * region.width + x * region.width / w] as f32 / 255.0;
                    if weight == 0.0 {
                        continue;
                    }
                    let px = &mut rgba[(y * w + x) * 4..][..3];
                    for (c, g) in px.iter_mut().zip(gain) {
                        let factor = 1.0 - weight + weight * g;
                        *c = srgb_encode(srgb_decode(*c) * factor);
                    }
                }
            }
        }
        missing
    }
}

/// One region's mask (8-bit, tightly packed), for `Calibration::bake_region_gain`.
pub struct RegionMask<'a> {
    pub id: &'a str,
    pub label: Option<&'a str>,
    pub mask: &'a [u8],
    pub width: usize,
    pub height: usize,
}

/// `WallDials` in `wall_model.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, PartialEq)]
pub struct WallDials {
    pub projector: [f32; 4],
    pub levels: [f32; 4],
}

impl Default for WallDials {
    fn default() -> Self {
        Calibration::default().dials()
    }
}

/// How blurred the photo `wall_compensate` divides by is, in canvas heights: the
/// effects' `_WALL_BLUR`. Corrects materials (brick vs stone, a dark roof), not cracks:
/// a sharp photo 2–3 px off the wall would draw a bright ghost of every crack and edge.
pub const CORRECTION_BLUR: f32 = 0.01;

/// The photo the Wall correction master divides by (`wall_compensate`): the
/// reflectance photo (tightly packed sRGB RGBA8, region gains baked in) blurred by
/// [`CORRECTION_BLUR`] in linear light. Weighted by where light can land (`coverage`,
/// one byte per pixel, the regions' union; None = everywhere), so a region's edge
/// reads its own material, not the sky beside it; far from every region it is black,
/// which `wall_compensate` leaves alone. A blurred field needs few texels, so it comes
/// back smaller (sampled bilinearly, by uv): `(rgba, width, height)`. The engine and
/// `--simulate` both build it here, so they divide by the same picture.
pub fn correction_photo(rgba: &[u8], width: u32, height: u32, coverage: Option<&[u8]>) -> (Vec<u8>, u32, u32) {
    let (w, h) = (width as usize, height as usize);
    let coverage = coverage.filter(|c| c.len() == w * h);
    let sigma = (CORRECTION_BLUR * height as f32).max(0.5);
    let step = ((sigma / 2.0) as usize).max(1);
    let (sw, sh) = (w.div_ceil(step), h.div_ceil(step));
    // Linear rgb × weight, and the weight, averaged into step × step cells.
    let linear: [f32; 256] = std::array::from_fn(|c| srgb_decode(c as u8));
    let mut cells = vec![[0.0f32; 4]; sw * sh];
    let mut counts = vec![0u32; sw * sh];
    for y in 0..h {
        for x in 0..w {
            let i = (y / step) * sw + x / step;
            let weight = coverage.map_or(1.0, |c| c[y * w + x] as f32 / 255.0);
            let p = &rgba[(y * w + x) * 4..][..3];
            let cell = &mut cells[i];
            for c in 0..3 {
                cell[c] += linear[p[c] as usize] * weight;
            }
            cell[3] += weight;
            counts[i] += 1;
        }
    }
    for (cell, &n) in cells.iter_mut().zip(&counts) {
        cell.iter_mut().for_each(|v| *v /= n.max(1) as f32);
    }
    // Three box passes ≈ a gaussian: each adds r(r+1)/3 to the variance.
    let s = sigma / step as f32;
    let radius = (((4.0 * s * s + 1.0).sqrt() - 1.0) * 0.5).round() as usize;
    for _ in 0..3 {
        box_blur(&mut cells, sw, sh, radius, 1, sw);
        box_blur(&mut cells, sh, sw, radius, sw, 1);
    }
    let out = cells
        .iter()
        .flat_map(|c| {
            let rgb = if c[3] > 1e-3 { [c[0] / c[3], c[1] / c[3], c[2] / c[3]] } else { [0.0; 3] };
            [srgb_encode(rgb[0]), srgb_encode(rgb[1]), srgb_encode(rgb[2]), 255]
        })
        .collect();
    (out, sw as u32, sh as u32)
}

/// A running-sum box blur of `radius` along one axis of a grid: `len` texels a line,
/// `lines` lines, `along` the stride between texels, `across` between lines. Outside
/// the grid counts as zero (no coverage), which the weight channel normalises away.
fn box_blur(grid: &mut [[f32; 4]], len: usize, lines: usize, radius: usize, along: usize, across: usize) {
    if radius == 0 {
        return;
    }
    let norm = 1.0 / (2 * radius + 1) as f32;
    let mut line = vec![[0.0f32; 4]; len];
    for l in 0..lines {
        for (i, v) in line.iter_mut().enumerate() {
            *v = grid[l * across + i * along];
        }
        let mut sum = [0.0f32; 4];
        for v in line.iter().take(radius.min(len)) {
            (0..4).for_each(|c| sum[c] += v[c]);
        }
        for i in 0..len {
            if let Some(v) = line.get(i + radius) {
                (0..4).for_each(|c| sum[c] += v[c]);
            }
            if i > radius {
                let v = line[i - radius - 1];
                (0..4).for_each(|c| sum[c] -= v[c]);
            }
            grid[l * across + i * along] = sum.map(|s| s * norm);
        }
    }
}

fn srgb_decode(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn srgb_encode(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let e = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (e * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn refuses_what_the_physics_cant_take() {
        for bad in [
            json!({ "brightness": 2 }),
            json!({ "projector_gain": -1 }),
            json!({ "projector_white": [1, -1, 1] }),
            json!({ "projector_white": [1, 1] }),
        ] {
            assert!(Calibration::from_value(bad.clone()).is_err(), "{bad}");
        }
        let cal = Calibration::from_value(json!({ "region_gain": { "roof": 0.5, "glass": [0, 0, 0.1] } })).unwrap();
        assert_eq!(cal.region_gain["roof"], RegionGain::All(0.5));
    }

    #[test]
    fn the_correction_photo_reads_each_regions_own_material() {
        // 800 px tall (an 8 px blur): stone on the left half, a blazing sky on the right,
        // outside every region.
        let (w, h) = (200u32, 800u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut coverage = vec![0u8; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let stone = x < 100;
                rgba[(y * w as usize + x) * 4..][..4].copy_from_slice(&if stone { [120, 120, 120, 255] } else { [255; 4] });
                coverage[y * w as usize + x] = if stone { 255 } else { 0 };
            }
        }
        let (out, ow, oh) = correction_photo(&rgba, w, h, Some(&coverage));
        assert!(ow < w && oh < h, "a blurred field needs fewer texels: {ow}x{oh}");
        let at = |x: u32, y: u32| out[((y * ow + x) * 4) as usize];
        // The stone's edge texel reads stone, not the sky beside it.
        let edge = (99 * ow / w).min(ow - 1);
        assert!((at(edge, oh / 2) as i32 - 120).abs() <= 2, "edge reads {}", at(edge, oh / 2));
        // Far from every region: black, which `wall_compensate` leaves as sent.
        assert_eq!(at(ow - 1, oh / 2), 0);
        // Without coverage the sky bleeds in.
        let (open, ..) = correction_photo(&rgba, w, h, None);
        assert!(open[((oh / 2 * ow + edge) * 4) as usize] > 130);
    }

    #[test]
    fn a_region_gain_changes_only_its_region() {
        let cal = Calibration::from_value(json!({ "region_gain": { "roof": 0 } })).unwrap();
        let mut rgba = vec![200u8; 2 * 4];
        let mask = [255u8, 0];
        let masks = [RegionMask { id: "r1", label: Some("roof"), mask: &mask, width: 2, height: 1 }];
        assert!(cal.bake_region_gain(&mut rgba, 2, 1, &masks).is_empty());
        assert_eq!(&rgba[..3], &[0, 0, 0]);
        assert_eq!(&rgba[4..7], &[200, 200, 200]);
        let unknown = Calibration::from_value(json!({ "region_gain": { "nope": 0 } })).unwrap();
        assert_eq!(unknown.bake_region_gain(&mut rgba, 2, 1, &masks), ["nope"]);
    }
}
