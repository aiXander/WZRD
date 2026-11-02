//! `overlay.set`: one image over everything in the final pass.
//!
//! It replaces pixels instead of adding light, so its dark pixels stay dark over
//! a bright layer, and it sits past the masters and the edge fade, so brightness 0
//! leaves it up. It lives in composite uv, so it warps with the content. Same
//! nature as the alignment test patterns: engine-wide, never scene content, so a
//! scene load or TAKE can't remove it, and runtime-only, so whoever set it re-sends
//! it after an engine restart.
//!
//! The pixels live on `GpuContext`, the sampling in `final_pass.wgsl`
//! (`over_overlay`). Contract: `docs/reference/render-engine.md` §2.12.

use std::path::Path;

use serde::Deserialize;
use serde_json::json;

/// `wgpu::Limits::default().max_texture_dimension_2d`.
const MAX_IMAGE_SIDE: u32 = 8192;

/// `overlay.set`'s params. Each one is optional: what's absent keeps its value.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayPatch {
    pub on: Option<bool>,
    /// PNG or JPEG: absolute, or relative to the scene dir. Sending it re-reads
    /// the file, so a regenerated image at the same path shows up.
    pub image: Option<String>,
    /// The image's top-left corner in composite uv (0..1, y down).
    pub x: Option<f32>,
    pub y: Option<f32>,
    /// Width as a fraction of the canvas width; height follows the image's aspect.
    pub size: Option<f32>,
    /// 0..1. Below 1 what's under the image shows through it.
    pub opacity: Option<f32>,
}

/// A decoded image: tightly packed RGBA8, sRGB-encoded.
pub struct OverlayImage {
    pub path: String,
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Decode an overlay image. Runs on the RPC caller's thread.
pub fn load_image(path: &str, scene_dir: &Path) -> Result<OverlayImage, String> {
    let full = scene_dir.join(path);
    let image = image::open(&full)
        .map_err(|e| format!("overlay image {}: {e}", full.display()))?
        .to_rgba8();
    let (width, height) = image.dimensions();
    if width > MAX_IMAGE_SIDE || height > MAX_IMAGE_SIDE {
        return Err(format!(
            "overlay image {} is {width}x{height}; the most a side can be is {MAX_IMAGE_SIDE}",
            full.display()
        ));
    }
    Ok(OverlayImage { path: path.to_string(), rgba: image.into_raw(), width, height })
}

#[derive(Debug, Clone)]
pub struct Overlay {
    on: bool,
    /// (path as sent, width, height)
    image: Option<(String, u32, u32)>,
    x: f32,
    y: f32,
    size: f32,
    opacity: f32,
}

impl Default for Overlay {
    fn default() -> Self {
        Self { on: false, image: None, x: 0.0, y: 0.0, size: 0.2, opacity: 1.0 }
    }
}

impl Overlay {
    /// This state with `patch` applied. An error leaves the caller's state as it
    /// was: the overlay on the wall keeps showing.
    pub fn patched(&self, patch: &OverlayPatch, image: Option<&OverlayImage>) -> Result<Self, String> {
        let mut next = self.clone();
        for (name, value) in [("x", patch.x), ("y", patch.y), ("size", patch.size), ("opacity", patch.opacity)] {
            if value.is_some_and(|v| !v.is_finite()) {
                return Err(format!("overlay {name} must be a finite number"));
            }
        }
        if let Some(size) = patch.size {
            if size <= 0.0 {
                return Err(format!("overlay size is a fraction of the canvas width, above 0; got {size}"));
            }
            next.size = size;
        }
        next.x = patch.x.unwrap_or(next.x);
        next.y = patch.y.unwrap_or(next.y);
        next.opacity = patch.opacity.map_or(next.opacity, |o| o.clamp(0.0, 1.0));
        next.on = patch.on.unwrap_or(next.on);
        if let Some(i) = image {
            next.image = Some((i.path.clone(), i.width, i.height));
        }
        if next.on && next.image.is_none() {
            return Err("overlay needs an image before it can be on".into());
        }
        Ok(next)
    }

    /// For the final pass: the rect `(x, y, 1/w, 1/h)` in composite uv and the
    /// opacity. `None` while it draws nothing. The canvas is `composite`, in px.
    pub fn uniforms(&self, composite: (u32, u32)) -> Option<([f32; 4], f32)> {
        let (_, iw, ih) = self.image.as_ref().filter(|_| self.on && self.opacity > 0.0)?;
        let h = self.size * (*ih as f32 / *iw as f32) * (composite.0 as f32 / composite.1.max(1) as f32);
        Some(([self.x, self.y, 1.0 / self.size, 1.0 / h], self.opacity))
    }

    /// The reply to `overlay.set`.
    pub fn to_json(&self) -> serde_json::Value {
        let (image, width, height) = match &self.image {
            Some((path, w, h)) => (Some(path.as_str()), Some(*w), Some(*h)),
            None => (None, None, None),
        };
        json!({
            "ok": true,
            "on": self.on,
            "image": image,
            "width": width,
            "height": height,
            "x": self.x,
            "y": self.y,
            "size": self.size,
            "opacity": self.opacity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(width: u32, height: u32) -> OverlayImage {
        OverlayImage { path: "qr.png".into(), rgba: Vec::new(), width, height }
    }

    /// `size` is a fraction of canvas **width** and the image keeps its aspect on
    /// any canvas: a square QR stretched on a 16:9 wall stops scanning.
    #[test]
    fn a_square_image_stays_square_on_a_wide_canvas() {
        let patch = OverlayPatch { on: Some(true), x: Some(0.1), y: Some(0.2), size: Some(0.25), ..Default::default() };
        let o = Overlay::default().patched(&patch, Some(&image(100, 100))).unwrap();
        let ([x, y, inv_w, inv_h], opacity) = o.uniforms((1600, 800)).unwrap();
        assert_eq!((x, y, opacity), (0.1, 0.2, 1.0));
        let (w_px, h_px) = (1600.0 / inv_w, 800.0 / inv_h);
        assert!((w_px - 400.0).abs() < 1e-3 && (h_px - 400.0).abs() < 1e-3, "{w_px}x{h_px}");
    }

    /// A slider move sends one field and must not reset the others, and a bad call
    /// must leave what's on the wall alone.
    #[test]
    fn a_patch_keeps_the_rest_and_a_refused_one_changes_nothing() {
        let on = OverlayPatch { on: Some(true), size: Some(0.5), ..Default::default() };
        let o = Overlay::default().patched(&on, Some(&image(10, 10))).unwrap();
        let moved = o.patched(&OverlayPatch { x: Some(0.3), ..Default::default() }, None).unwrap();
        assert_eq!((moved.x, moved.size, moved.on), (0.3, 0.5, true));

        for bad in [
            OverlayPatch { size: Some(0.0), ..Default::default() },
            OverlayPatch { x: Some(f32::NAN), ..Default::default() },
        ] {
            assert!(o.patched(&bad, None).is_err());
        }
        assert!(Overlay::default().patched(&OverlayPatch { on: Some(true), ..Default::default() }, None).is_err());
    }

    /// Off, and opacity 0, cost the wall nothing: no rect means no texture read.
    #[test]
    fn nothing_drawn_gives_no_uniforms() {
        let o = Overlay::default().patched(&OverlayPatch { on: Some(true), ..Default::default() }, Some(&image(1, 1))).unwrap();
        assert!(o.uniforms((10, 10)).is_some());
        let off = o.patched(&OverlayPatch { on: Some(false), ..Default::default() }, None).unwrap();
        assert!(off.uniforms((10, 10)).is_none());
        let clear = o.patched(&OverlayPatch { opacity: Some(0.0), ..Default::default() }, None).unwrap();
        assert!(clear.uniforms((10, 10)).is_none());
    }
}
