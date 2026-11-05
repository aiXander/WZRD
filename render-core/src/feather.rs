//! Edge fade: a region or group's soft edge, baked into the mask atlas.
//!
//! A surface property like a region's name, so it lives in `identity.json`:
//! `edge_fade` (region id → size) and `group_edge_fade` (group id → size), as a
//! fraction of `mean(width, height)`, so a pack rebuilt at another size keeps its
//! look. The bake itself works in pack pixels ([`fade_px`]). Not an effect and
//! not per leg: every effect reads the atlas through `mask` / `sample_mask`, so
//! it costs nothing per frame, needs no shader change, and reaches both legs the
//! moment the bake lands.
//!
//! The fade only goes inward: a baked slice is never brighter than the raw
//! mask, so no light lands outside the shape and every region's scissor (its
//! raw mask's support) stays valid.
//!
//! - A **region** bakes in place: slice `i` holds that region's faded mask.
//! - A **group** fades its union, so seams between members don't fade. A member
//!   can sit in many groups and also light up alone, so each member of a faded
//!   group gets its own extra slice past `region_count`. A group at 0 has no
//!   slices: its members draw with their own fades.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use anyhow::{Context, Result};
use crossbeam_channel::Receiver;

/// Touching regions leave hairline cracks between their masks (seen on real
/// segmentations). In a group's union those would read as edges and fade into
/// dark blobs, so gaps up to twice this are closed first.
const SEAM_CLOSE_PX: f32 = 3.0;

/// Past this a fade is one long gradient over the whole canvas.
pub const MAX_FADE: f32 = 1.0;

/// A saved fade size in this pack's pixels. Anything above 0 is at least one
/// texel, and the short side is as far as a distance can reach.
pub fn fade_px(fraction: f32, width: u32, height: u32) -> u32 {
    if fraction <= 0.0 {
        return 0;
    }
    let px = fraction * (width + height) as f32 * 0.5;
    (px.round() as u32).clamp(1, width.min(height).max(1))
}

/// One atlas slice to bake: `member`'s mask × the fade of `shape`'s union.
#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    pub out: u32,
    pub member: u32,
    pub shape: Vec<u32>,
    pub px: u32,
}

/// What the atlas should hold for a given `identity.json`.
#[derive(Debug, Clone, Default)]
pub struct FeatherLayout {
    /// Every faded slice.
    pub slots: Vec<Slot>,
    /// Group id → member's region slice → the slice to draw it from.
    pub group_slices: HashMap<String, HashMap<u32, u32>>,
    /// Atlas slices needed: `region_count` + the group slices.
    pub layers: u32,
}

impl FeatherLayout {
    /// Lay out the slices. A group that would pass `max_layers` is left out with
    /// a warning: its members draw with their own fades.
    pub fn new(
        id_to_slice: &HashMap<String, u32>,
        group_to_slices: &HashMap<String, Vec<u32>>,
        feather: &BTreeMap<String, u32>,
        group_feather: &BTreeMap<String, u32>,
        region_count: u32,
        max_layers: u32,
    ) -> Self {
        let mut layout = Self { layers: region_count, ..Self::default() };
        for (id, &px) in feather {
            if let (Some(&slice), true) = (id_to_slice.get(id), px > 0) {
                layout.slots.push(Slot { out: slice, member: slice, shape: vec![slice], px });
            }
        }
        for (gid, &px) in group_feather {
            let Some(members) = group_to_slices.get(gid).filter(|m| px > 0 && !m.is_empty()) else {
                continue;
            };
            if layout.layers + members.len() as u32 > max_layers {
                log::warn!("group {gid:?}: no atlas room for its edge fade (cap {max_layers}), using its members' own");
                continue;
            }
            let mut slices = HashMap::with_capacity(members.len());
            for &member in members {
                let out = layout.layers;
                layout.layers += 1;
                slices.insert(member, out);
                layout.slots.push(Slot { out, member, shape: members.clone(), px });
            }
            layout.group_slices.insert(gid.clone(), slices);
        }
        layout
    }

    /// The slice a pass on `slice` draws from when its layer targets `group`.
    pub fn draw_slice(&self, group: Option<&str>, slice: u32) -> u32 {
        group
            .and_then(|g| self.group_slices.get(g))
            .and_then(|m| m.get(&slice))
            .copied()
            .unwrap_or(slice)
    }

    /// The slots to bake to get from `baked` to this layout. A region slot that
    /// went away comes back as `px: 0` (restore the raw mask).
    pub fn changes(&self, baked: &HashMap<u32, Slot>, region_count: u32) -> Vec<Slot> {
        let mut out: Vec<Slot> = self
            .slots
            .iter()
            .filter(|s| baked.get(&s.out) != Some(s))
            .cloned()
            .collect();
        for &slice in baked.keys().filter(|&&s| s < region_count) {
            if !self.slots.iter().any(|s| s.out == slice) {
                out.push(Slot { out: slice, member: slice, shape: vec![slice], px: 0 });
            }
        }
        out
    }
}

/// Bake `slots`: `mask(slice)` gives a region's raw mask. The fade is shared by
/// a group's members, so it's computed once per shape + size.
pub fn bake_slots(
    slots: &[Slot],
    width: usize,
    height: usize,
    mask: &mut dyn FnMut(u32) -> Result<Vec<u8>>,
) -> Result<Vec<(u32, Vec<u8>)>> {
    let mut masks: HashMap<u32, Vec<u8>> = HashMap::new();
    let mut ramps: HashMap<(Vec<u32>, u32), Vec<u8>> = HashMap::new();
    let mut out = Vec::with_capacity(slots.len());
    for slot in slots {
        for &s in slot.shape.iter().chain([&slot.member]) {
            if let std::collections::hash_map::Entry::Vacant(e) = masks.entry(s) {
                e.insert(mask(s)?);
            }
        }
        if slot.px == 0 {
            out.push((slot.out, masks[&slot.member].clone()));
            continue;
        }
        let ramp = ramps.entry((slot.shape.clone(), slot.px)).or_insert_with(|| {
            let mut union = vec![0u8; width * height];
            for s in &slot.shape {
                // Summed, not maxed: two antialiased edges meeting at a seam
                // are each below half but together solid.
                for (u, &v) in union.iter_mut().zip(&masks[s]) {
                    *u = u.saturating_add(v);
                }
            }
            fade_ramp(&union, width, height, slot.px, slot.shape.len() > 1)
        });
        let baked = masks[&slot.member]
            .iter()
            .zip(ramp.iter())
            .map(|(&m, &r)| ((m as u32 * r as u32 + 127) / 255) as u8)
            .collect();
        out.push((slot.out, baked));
    }
    Ok(out)
}

/// A finished background bake, ready to upload and commit.
pub struct Baked {
    pub layout: FeatherLayout,
    pub applied: Vec<Slot>,
    pub slices: Vec<(u32, Vec<u8>)>,
}

/// Bake off the render thread: decoding masks and distance transforms take tens
/// of ms per slice, which would drop frames on the wall. `masks` is indexed by
/// region slice. A failure logs and drops the channel (the wall keeps what it has).
pub fn spawn_bake(
    layout: FeatherLayout,
    changes: Vec<Slot>,
    masks: Vec<PathBuf>,
    width: u32,
    height: u32,
) -> Receiver<Baked> {
    let (tx, rx) = crossbeam_channel::bounded(1);
    std::thread::Builder::new()
        .name("edge-fade-bake".into())
        .spawn(move || {
            let mut read = |slice: u32| -> Result<Vec<u8>> {
                let path = &masks[slice as usize];
                let img = image::open(path)
                    .with_context(|| format!("opening mask {}", path.display()))?
                    .into_luma8();
                anyhow::ensure!(
                    img.dimensions() == (width, height),
                    "mask {} changed size on disk",
                    path.display()
                );
                Ok(img.into_raw())
            };
            match bake_slots(&changes, width as usize, height as usize, &mut read) {
                Ok(slices) => {
                    let _ = tx.send(Baked { layout, applied: changes, slices });
                }
                Err(e) => log::warn!("edge fade bake failed: {e:#}"),
            }
        })
        .expect("spawning a thread");
    rx
}

/// How much of the light a shape keeps per texel: 0 at its edge, a smooth S up
/// to 255 at `px` inside. A plain distance ramp spikes at corners and shows
/// every bump of a segmented edge, so the distance is blurred first. The canvas
/// border counts as an edge: the projected image stops there too.
/// `close_seams` closes hairline gaps first (see [`SEAM_CLOSE_PX`]).
fn fade_ramp(shape: &[u8], w: usize, h: usize, px: u32, close_seams: bool) -> Vec<u8> {
    let inside: Vec<bool> = shape.iter().map(|&v| v >= 128).collect();
    let mut dist = if close_seams { closed_depth(&inside, w, h) } else { distance_to_false(&inside, w, h) };
    let r = px as f32;
    for (i, d) in dist.iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let border = (x + 1).min(y + 1).min(w - x).min(h - y) as f32;
        *d = (d.min(border) / r).min(1.0);
    }
    let radius = (px as f32 / 6.0).round() as usize;
    if radius > 0 {
        for _ in 0..3 {
            box_blur(&mut dist, w, h, radius);
        }
    }
    // Blurring lifts a straight edge off 0 by E[max(0, X)] for the blur's X;
    // remap so the ramp starts at the edge again.
    let var = 3.0 * (((2 * radius + 1) * (2 * radius + 1) - 1) as f32) / 12.0;
    let lift = (var.sqrt() / (2.0 * std::f32::consts::PI).sqrt() / r).min(0.9);
    dist.iter()
        .map(|&g| {
            let t = ((g - lift) / (1.0 - lift)).clamp(0.0, 1.0);
            (t * t * (3.0 - 2.0 * t) * 255.0).round() as u8
        })
        .collect()
}

/// How deep each texel sits inside `inside` once its hairline seams are closed
/// (grown by [`SEAM_CLOSE_PX`], then shrunk back), in texels; 0 outside. A merged
/// shape's joins are not edges, here and in its region distance (`surface.rs`).
pub(crate) fn closed_depth(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    let outside: Vec<bool> = inside.iter().map(|&v| !v).collect();
    let grown: Vec<bool> = distance_to_false(&outside, w, h).iter().map(|&d| d <= SEAM_CLOSE_PX).collect();
    let mut d = distance_to_false(&grown, w, h);
    d.iter_mut().for_each(|v| *v = (*v - SEAM_CLOSE_PX).max(0.0));
    d
}

/// Euclidean distance from each texel to the nearest `false` one, in texels
/// (Felzenszwalb & Huttenlocher, linear time); infinite when there is none.
pub(crate) fn distance_to_false(set: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut sq: Vec<f64> = set.iter().map(|&v| if v { f64::INFINITY } else { 0.0 }).collect();
    let n = w.max(h);
    let (mut line, mut sites, mut bounds, mut out) =
        (vec![0.0f64; n], vec![0usize; n], vec![0.0f64; n + 1], vec![0.0f64; n]);
    for x in 0..w {
        for y in 0..h {
            line[y] = sq[y * w + x];
        }
        lower_envelope(&line[..h], &mut out[..h], &mut sites, &mut bounds);
        for y in 0..h {
            sq[y * w + x] = out[y];
        }
    }
    for row in sq.chunks_exact_mut(w) {
        line[..w].copy_from_slice(row);
        lower_envelope(&line[..w], row, &mut sites, &mut bounds);
    }
    sq.iter().map(|&v| v.sqrt() as f32).collect()
}

/// One axis of the distance transform: `out[q] = min_p (q - p)² + f[p]`.
fn lower_envelope(f: &[f64], out: &mut [f64], sites: &mut [usize], bounds: &mut [f64]) {
    let mut k: isize = -1;
    for q in 0..f.len() {
        if f[q].is_infinite() {
            continue;
        }
        let fq = f[q] + (q * q) as f64;
        let mut s = f64::NEG_INFINITY;
        while k >= 0 {
            let p = sites[k as usize];
            s = (fq - (f[p] + (p * p) as f64)) / (2 * (q - p)) as f64;
            if s > bounds[k as usize] {
                break;
            }
            k -= 1;
        }
        k += 1;
        sites[k as usize] = q;
        bounds[k as usize] = if k == 0 { f64::NEG_INFINITY } else { s };
    }
    if k < 0 {
        out.fill(f64::INFINITY);
        return;
    }
    let mut at = 0usize;
    for (q, o) in out.iter_mut().enumerate() {
        while (at as isize) < k && bounds[at + 1] < q as f64 {
            at += 1;
        }
        let p = sites[at];
        let d = q as f64 - p as f64;
        *o = d * d + f[p];
    }
}

/// One separable box blur, edges clamped, by running sums.
fn box_blur(data: &mut [f32], w: usize, h: usize, radius: usize) {
    let mut line = vec![0.0f32; w.max(h)];
    let width = (2 * radius + 1) as f32;
    let mut run = |get: &dyn Fn(usize) -> usize, n: usize, data: &mut [f32]| {
        for i in 0..n {
            line[i] = data[get(i)];
        }
        let at = |i: isize| line[i.clamp(0, n as isize - 1) as usize];
        let mut sum: f32 = (-(radius as isize)..=radius as isize).map(at).sum();
        for i in 0..n as isize {
            data[get(i as usize)] = sum / width;
            sum += at(i + radius as isize + 1) - at(i - radius as isize);
        }
    };
    for y in 0..h {
        run(&|x| y * w + x, w, data);
    }
    for x in 0..w {
        run(&|y| y * w + x, h, data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 200;
    const H: usize = 100;
    /// The first texel inside an edge: the ramp has just started.
    const FAINT: u8 = 16;

    /// A mask lit on `x0 <= x < x1`, `y0 <= y < y1`.
    fn rect(x0: usize, y0: usize, x1: usize, y1: usize) -> Vec<u8> {
        let mut m = vec![0u8; W * H];
        for y in y0..y1 {
            m[y * W + x0..y * W + x1].fill(255);
        }
        m
    }

    fn bake_one(masks: &[Vec<u8>], slot: Slot) -> Vec<u8> {
        let mut read = |s: u32| Ok(masks[s as usize].clone());
        bake_slots(&[slot], W, H, &mut read).unwrap().remove(0).1
    }

    fn at(m: &[u8], x: usize, y: usize) -> u8 {
        m[y * W + x]
    }

    #[test]
    fn a_fade_size_scales_with_the_canvas() {
        assert_eq!(fade_px(0.0, 1376, 768), 0);
        assert_eq!(fade_px(0.1, 1376, 768), 107);
        assert_eq!(fade_px(0.1, 2752, 1536), 214, "twice the canvas, twice the texels");
        assert_eq!(fade_px(1e-5, 1376, 768), 1, "never rounds away");
        assert_eq!(fade_px(1.0, 200, 100), 100, "the short side is as far as it goes");
    }

    #[test]
    fn distance_transform_matches_brute_force() {
        let set: Vec<bool> = (0..W * H).map(|i| (i * 7919) % 37 != 0).collect();
        let got = distance_to_false(&set, W, H);
        let zeros: Vec<(i64, i64)> = (0..W * H)
            .filter(|&i| !set[i])
            .map(|i| ((i % W) as i64, (i / W) as i64))
            .collect();
        for i in (0..W * H).step_by(97) {
            let (x, y) = ((i % W) as i64, (i / W) as i64);
            let want = zeros.iter().map(|&(a, b)| (x - a).pow(2) + (y - b).pow(2)).min().unwrap();
            assert!((got[i] - (want as f32).sqrt()).abs() < 1e-3, "at {i}");
        }
        assert!(distance_to_false(&[true; 16], 4, 4).iter().all(|d| d.is_infinite()));
    }

    #[test]
    fn a_fade_climbs_inward_and_never_adds_light() {
        let raw = rect(50, 20, 150, 80);
        let baked = bake_one(std::slice::from_ref(&raw), Slot { out: 0, member: 0, shape: vec![0], px: 20 });
        assert!(baked.iter().zip(&raw).all(|(b, r)| b <= r), "a fade only takes light away");
        assert!(at(&baked, 50, 50) < FAINT, "nothing right at the edge");
        assert_eq!(at(&baked, 100, 50), 255, "deep inside is untouched");
        let across: Vec<u8> = (50..75).map(|x| at(&baked, x, 50)).collect();
        assert!(across.windows(2).all(|p| p[0] <= p[1]), "{across:?}");
        assert!((64..192).contains(&at(&baked, 60, 50)), "halfway is mid-grey: {across:?}");
    }

    #[test]
    fn the_canvas_border_is_an_edge() {
        let full = vec![255u8; W * H];
        let baked = bake_one(&[full], Slot { out: 0, member: 0, shape: vec![0], px: 20 });
        assert!(at(&baked, 0, 50) < FAINT);
        assert!(at(&baked, W - 1, H - 1) < FAINT);
        assert_eq!(at(&baked, W / 2, H / 2), 255);
    }

    /// Two touching rectangles with a 1 px crack: alone each fades at the
    /// seam; as a group the seam stays lit and only the outline fades.
    #[test]
    fn a_group_fades_its_outline_not_its_seams() {
        let masks = [rect(20, 20, 99, 80), rect(100, 20, 180, 80)];
        let shape = vec![0, 1];
        let left = bake_one(&masks, Slot { out: 2, member: 0, shape: shape.clone(), px: 10 });
        let right = bake_one(&masks, Slot { out: 3, member: 1, shape, px: 10 });
        assert_eq!(at(&left, 98, 50), 255, "seam stays lit");
        assert_eq!(at(&right, 100, 50), 255, "seam stays lit");
        assert!(at(&left, 20, 50) < FAINT, "outline fades");
        assert!(at(&right, 179, 50) < FAINT, "outline fades");
        assert_eq!(at(&left, 150, 50), 0, "a member stays inside its own mask");
        let alone = bake_one(&masks, Slot { out: 0, member: 0, shape: vec![0], px: 10 });
        assert!(at(&alone, 98, 50) < FAINT, "not vacuous: alone the seam is an edge");
    }

    #[test]
    fn layout_and_changes() {
        let ids: HashMap<String, u32> = [("a".to_string(), 0), ("b".to_string(), 1), ("c".to_string(), 2)].into();
        let groups: HashMap<String, Vec<u32>> = [("g".to_string(), vec![0, 1])].into();
        let map = |pairs: &[(&str, u32)]| pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect::<BTreeMap<_, _>>();
        let layout = |regions: &[(&str, u32)], grouped: &[(&str, u32)], cap| {
            FeatherLayout::new(&ids, &groups, &map(regions), &map(grouped), 3, cap)
        };

        let l = layout(&[("c", 8), ("gone", 8)], &[("g", 12), ("gone", 12)], 256);
        assert_eq!(l.layers, 5, "3 regions + 2 group slices; stale ids are ignored");
        assert_eq!(l.draw_slice(None, 2), 2);
        assert_eq!(l.draw_slice(Some("g"), 1), 4);
        assert_eq!(l.draw_slice(Some("other"), 1), 1);
        assert_eq!(l.draw_slice(Some("g"), 2), 2, "not a member");

        // Nothing to do once applied; a changed fade rebakes only what moved.
        let baked: HashMap<u32, Slot> = l.slots.iter().map(|s| (s.out, s.clone())).collect();
        assert!(l.changes(&baked, 3).is_empty());
        let next = layout(&[("c", 9)], &[("g", 12)], 256);
        assert_eq!(next.changes(&baked, 3).iter().map(|s| s.out).collect::<Vec<_>>(), [2]);

        // A region set back to 0 restores its raw mask; group slices just retire.
        let off = layout(&[], &[], 256);
        let restore = off.changes(&baked, 3);
        assert_eq!(restore, [Slot { out: 2, member: 2, shape: vec![2], px: 0 }]);
        assert_eq!(off.draw_slice(Some("g"), 1), 1, "members draw with their own fades");

        let full = layout(&[], &[("g", 12)], 4);
        assert_eq!((full.layers, full.draw_slice(Some("g"), 0)), (3, 0), "over the cap: no group slices");
    }
}
