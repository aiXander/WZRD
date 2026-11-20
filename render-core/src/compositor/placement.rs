//! Where a pass draws: scissors, a canvas or merged layer's one surface, and the
//! C5 placement of an image in its box. Pure geometry, no GPU.

use super::*;

/// The pixels of a stage's box, a pixel wider each way for the linear filter of
/// whoever samples its edge.
pub(super) fn box_scissor(box_uv: [f32; 4], (cw, ch): (u32, u32)) -> [u32; 4] {
    let axis = |lo: f32, hi: f32, px: u32| {
        let a = ((lo * px as f32).floor() - 1.0).clamp(0.0, px as f32) as u32;
        let b = ((hi * px as f32).ceil() + 1.0).clamp(0.0, px as f32) as u32;
        (a, b.saturating_sub(a))
    };
    let (x, w) = axis(box_uv[0], box_uv[2], cw);
    let (y, h) = axis(box_uv[1], box_uv[3], ch);
    [x, y, w, h]
}

/// Pixel scissor `[x, y, w, h]` on a `canvas_px` composite for a region whose
/// mask is non-zero only inside `support_uv` (on a `mask_px` atlas).
///
/// Provably lossless for an effect scaled by its `mask` argument: the
/// linear mask filter reaches half a texel past the support, so outside
/// `support ± 1 texel` (+1 composite pixel of rounding slack) every
/// fragment's mask is exactly 0. Zero-area support → zero-area rect.
pub(crate) fn region_scissor(support_uv: [f32; 4], mask_px: (u32, u32), canvas_px: (u32, u32)) -> [u32; 4] {
    let [u0, v0, u1, v1] = support_uv;
    if u1 <= u0 || v1 <= v0 {
        return [0, 0, 0, 0];
    }
    let axis = |lo: f32, hi: f32, texels: u32, px: u32| -> (u32, u32) {
        let pad = 1.0 / texels.max(1) as f32;
        let a = ((lo - pad) * px as f32).floor() - 1.0;
        let b = ((hi + pad) * px as f32).ceil() + 1.0;
        let a = a.clamp(0.0, px as f32) as u32;
        let b = b.clamp(0.0, px as f32) as u32;
        (a, b.saturating_sub(a))
    };
    let (x, w) = axis(u0, u1, mask_px.0, canvas_px.0);
    let (y, h) = axis(v0, v1, mask_px.1, canvas_px.1);
    [x, y, w, h]
}

/// The deck row a `canvas` layer sits on (the app's `CANVAS_TARGET`).
pub(super) const CANVAS_TARGET: &str = "_canvas";

/// A `canvas` layer's one surface: the whole frame, centred, as its own box.
pub(super) fn canvas_surface() -> (RegionIdentity, [f32; 4]) {
    let identity = RegionIdentity {
        region_seed: seed01(CANVAS_TARGET),
        region_index: 0,
        region_count: 1,
        centroid_uv: [0.5, 0.5],
        bbox_uv: [0.0, 0.0, 1.0, 1.0],
    };
    (identity, [0.0, 0.0, 1.0, 1.0])
}

/// The one surface a `merge: true` layer's passes share (each keeps its own
/// mask slice, scissor and `z`): the identity every pass reads, and the box a
/// `placement: "region"` clip lands in. So one shader or clip spans the members
/// instead of restarting in each.
pub(super) fn merged_surface(pack: &LoadedPack, slices: &[u32]) -> (RegionIdentity, [f32; 4]) {
    let mut ids: Vec<&str> = slices
        .iter()
        .map(|&s| pack.manifest.regions[s as usize].id.as_str())
        .collect();
    ids.sort_unstable();

    let mut bbox_uv = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    let (mut weight, mut cx, mut cy) = (0.0f64, 0.0f64, 0.0f64);
    for &s in slices {
        let geom = &pack.geoms[s as usize];
        let [x0, y0, x1, y1] = geom.bbox_uv;
        bbox_uv = [bbox_uv[0].min(x0), bbox_uv[1].min(y0), bbox_uv[2].max(x1), bbox_uv[3].max(y1)];
        let w = pack.mask_weights[s as usize];
        weight += w;
        cx += geom.centroid_uv[0] as f64 * w;
        cy += geom.centroid_uv[1] as f64 * w;
    }
    let centroid_uv = if weight > 0.0 {
        [(cx / weight) as f32, (cy / weight) as f32]
    } else {
        // All-zero masks: nothing draws, any point in the union will do.
        [(bbox_uv[0] + bbox_uv[2]) * 0.5, (bbox_uv[1] + bbox_uv[3]) * 0.5]
    };
    let identity = RegionIdentity {
        region_seed: seed01(&ids.join(",")),
        region_index: 0,
        region_count: 1,
        centroid_uv,
        bbox_uv,
    };
    (identity, pack.group_box_uv(slices))
}

/// C5 placement rect (uv) for one pass. The target box is the whole canvas,
/// or `region_box`: the region's own padded `source_box` (C4; `bbox` when the
/// pack has none), or a merged surface's shared box, so one clip fits whichever
/// region it is bound to. The image is
/// then fit into the box uniformly and centred — "contain", never stretched
/// (the D8 rule: a clip rendered at a model's native aspect is close to, not
/// exactly, its box; contain is the exact inverse of the model's
/// cover-crop). Outside the fitted rect `sample_image` is transparent.
///
/// That is the default. A deck clip that wasn't rendered for this surface
/// names its own: `bounds` = the target's tight rectangle (`bbox`, a merged
/// group's union), a turn (`rotate`), `fit` = how it resizes into the box,
/// then zoom, pan and flips on the result. A flip inverts the rect, which
/// `with_image` honours; a quarter turn is a transposed read plus one flip.
pub(super) fn image_box(
    place: ImagePlace,
    region_box: [f32; 4],
    bbox: [f32; 4],
    image_px: (u32, u32),
    canvas_px: (u32, u32),
) -> ImageRect {
    let target = match place.placement {
        ImagePlacement::Canvas => [0.0, 0.0, 1.0, 1.0],
        ImagePlacement::Region => region_box,
        ImagePlacement::Bounds => bbox,
    };
    let box_px = ((target[2] - target[0]) * canvas_px.0 as f32, (target[3] - target[1]) * canvas_px.1 as f32);
    let image_aspect = image_px.0.max(1) as f32 / image_px.1.max(1) as f32;
    let rotate = match place.rotate {
        // Portrait on landscape or the reverse; a square either way has no "wrong" way up.
        ImageRotate::Cw | ImageRotate::Ccw
            if place.rotate_auto && (image_aspect - 1.0) * (box_px.0 - box_px.1) >= 0.0 =>
        {
            ImageRotate::None
        }
        r => r,
    };
    let turned = matches!(rotate, ImageRotate::Cw | ImageRotate::Ccw);
    let (iw, ih) = if turned { (image_px.1, image_px.0) } else { image_px };

    // Mirror: the fit is a cover of the pair, and the rect is its first copy.
    let (fit, mirror) = match place.fit {
        ImageFit::Mirror => (ImageFit::Fill, mirror_axis((iw, ih), box_px)),
        fit => (fit, 0),
    };
    let pair = match mirror {
        IMAGE_MIRROR_X => (iw * 2, ih),
        IMAGE_MIRROR_Y => (iw, ih * 2),
        _ => (iw, ih),
    };
    let [x0, y0, x1, y1] = fit_uv(fit, target, pair, canvas_px);
    let (hw, hh) = ((x1 - x0) * 0.5 * place.zoom, (y1 - y0) * 0.5 * place.zoom);
    let cx = (x0 + x1) * 0.5 + place.pan[0] * (target[2] - target[0]);
    let cy = (y0 + y1) * 0.5 + place.pan[1] * (target[3] - target[1]);
    let (l, t) = (cx - hw, cy - hh);
    let r = if mirror == IMAGE_MIRROR_X { cx } else { cx + hw };
    let b = if mirror == IMAGE_MIRROR_Y { cy } else { cy + hh };

    // Clockwise, the image's "down" points screen-left; counter-clockwise, its "right" points up.
    let flip_x = place.flip_h ^ matches!(rotate, ImageRotate::Cw | ImageRotate::Half);
    let flip_y = place.flip_v ^ matches!(rotate, ImageRotate::Ccw | ImageRotate::Half);
    let (l, r) = if flip_x { (r, l) } else { (l, r) };
    let (t, b) = if flip_y { (b, t) } else { (t, b) };
    ImageRect { uv: [l, t, r, b], mode: mirror | if turned { IMAGE_TRANSPOSE } else { 0 } }
}

/// The axis a `mirror` fit doubles the image along (`IMAGE_MIRROR_X` / `_Y`), or
/// 0: a plain fill. Doubling pays when it cuts less of the image than covering
/// the box with one copy does, which is when their aspects differ by over √2.
fn mirror_axis(image_px: (u32, u32), box_px: (f32, f32)) -> u32 {
    if box_px.0 <= 0.0 || box_px.1 <= 0.0 {
        return 0;
    }
    let ratio = (box_px.0 / box_px.1) / (image_px.0.max(1) as f32 / image_px.1.max(1) as f32);
    if ratio > std::f32::consts::SQRT_2 {
        IMAGE_MIRROR_X
    } else if ratio < std::f32::consts::FRAC_1_SQRT_2 {
        IMAGE_MIRROR_Y
    } else {
        0
    }
}

/// Resize an `image_px`-sized image into `target` (uv on a `canvas_px`
/// canvas), centred. Aspects compare in pixels, not uv.
pub(super) fn fit_uv(fit: ImageFit, target: [f32; 4], image_px: (u32, u32), canvas_px: (u32, u32)) -> [f32; 4] {
    let [x0, y0, x1, y1] = target;
    let box_w = (x1 - x0) * canvas_px.0 as f32;
    let box_h = (y1 - y0) * canvas_px.1 as f32;
    let (iw, ih) = (image_px.0.max(1) as f32, image_px.1.max(1) as f32);
    if box_w <= 0.0 || box_h <= 0.0 {
        return target;
    }
    let scale = match fit {
        ImageFit::Stretch => return target,
        ImageFit::Contain => (box_w / iw).min(box_h / ih),
        ImageFit::Fill | ImageFit::Mirror => (box_w / iw).max(box_h / ih),
        ImageFit::Original => 1.0,
    };
    let (fw, fh) = (iw * scale / canvas_px.0 as f32, ih * scale / canvas_px.1 as f32);
    let (cx, cy) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
    [cx - fw * 0.5, cy - fh * 0.5, cx + fw * 0.5, cy + fh * 0.5]
}
