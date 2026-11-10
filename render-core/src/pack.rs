//! Pack loader.
//!
//! Reads a pack directory written by `wzrd.pack` (Python) — the
//! offline ↔ runtime data contract (§4.1, D3). Region masks land in a single
//! `Texture2DArray<R8>` (D4), keyed by stable semantic `id` so scene layers
//! survive re-shoots and re-segmentations (D7).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::feather::{FeatherLayout, Slot};

/// Hard cap from D4 — `Texture2DArray<R8>` slice budget.
pub const MAX_REGIONS: usize = 256;

/// Schema version this loader understands. Refuses unknown majors.
pub const PACK_VERSION: u32 = 1;

/// Cells per axis of [`LoadedPack::coverage`]: plenty for a mean brightness.
pub const COVERAGE_GRID: usize = 128;

#[derive(Debug, Clone, Deserialize)]
pub struct PackManifest {
    pub version: u32,
    pub projector_resolution: [u32; 2],
    /// Path to the original capture (relative to pack dir). The engine
    /// never reads it; the field stays so serde keeps type-checking what
    /// `wzrd/pack.py` writes.
    #[serde(default)]
    #[allow(dead_code)]
    pub source_capture: Option<String>,
    /// Path to the darkened/aligned surface. Read by the surface bundle
    /// (`surface.rs`), the Wall correction (`core/preview.rs`) and layers that
    /// read the surface photo (`compositor/images.rs`).
    #[serde(default)]
    pub surface: Option<String>,
    /// The bright crop `surface` was darkened from: the preview's lit view.
    #[serde(default)]
    pub surface_lit: Option<String>,
    #[serde(alias = "layers")]
    pub regions: Vec<RegionEntry>,
    #[serde(default)]
    pub groups: Vec<GroupEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RegionEntry {
    pub id: String,
    pub mask: String,
    #[serde(default)]
    pub label: Option<String>,
    /// Old data: each tag is membership of the group of that id, folded into
    /// `PackManifest::groups` at load (nothing else reads this).
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub bbox: Option<[i32; 4]>,
    /// The padded box `extract_color_regions` grows around the
    /// region to a generation-native aspect — where a clip bound with
    /// `placement: "region"` is stretched into. Same convention as `bbox`
    /// (mask pixel space, max-exclusive); may reach past the canvas edge.
    #[serde(default)]
    pub source_box: Option<[i32; 4]>,
    #[serde(default)]
    pub centroid: Option<[f32; 2]>,
    /// Unread by the engine, like `parent`; both stay so serde keeps
    /// type-checking what `wzrd/pack.py` writes.
    #[serde(default)]
    #[allow(dead_code)]
    pub area_px: Option<u64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub parent: Option<String>,
    #[serde(default)]
    pub z: i32,
}

impl RegionEntry {
    /// `source_box` when it has area; an empty or inverted one is no box.
    fn valid_source_box(&self) -> Option<[i32; 4]> {
        self.source_box.filter(|b| b[2] > b[0] && b[3] > b[1])
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct GroupEntry {
    pub id: String,
    pub members: Vec<String>,
}

/// §5.13 identity sidecar (`<pack_dir>/identity.json`) — human-authored,
/// pack-adjacent metadata overlaid at load time. Keeps `pack.json`
/// machine-authored and "pack ids stable, period": groups and labels are a
/// property of the *surface* (not a performance, so not scene.json; not the
/// pack, so re-segmentation never eats them). Engine-written via
/// `identity.setGroups`; the same file later carries the §2.2 re-import
/// identity table.
pub const IDENTITY_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IdentityFile {
    pub version: u32,
    /// Group id → member region ids. A group with the same id as a pack
    /// group *replaces* it in the merged view; `[]` is a tombstone (a pack
    /// group the operator deleted stays gone).
    pub groups: BTreeMap<String, Vec<String>>,
    /// Region id → human label. Overrides the pack manifest's `label`.
    pub labels: BTreeMap<String, String>,
    /// Region id → edge fade as a fraction of `mean(width, height)`
    /// ([`crate::feather`]), so a pack rebuilt at another size keeps its look.
    /// Absent = hard.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub edge_fade: BTreeMap<String, f32>,
    /// Group id → edge fade of the group's outline, replacing its members' own.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub group_edge_fade: BTreeMap<String, f32>,
    /// Older files: the same two in pack pixels. Read once at load
    /// ([`Self::adopt_pixel_fades`]), never written.
    #[serde(rename = "feather", skip_serializing)]
    legacy_feather: BTreeMap<String, u32>,
    #[serde(rename = "group_feather", skip_serializing)]
    legacy_group_feather: BTreeMap<String, u32>,
}

impl IdentityFile {
    /// Pixel fades become fractions of this pack's size. A value already in the
    /// new keys wins.
    fn adopt_pixel_fades(&mut self, width: u32, height: u32) {
        let mean = (width + height) as f32 * 0.5;
        for (id, px) in std::mem::take(&mut self.legacy_feather) {
            self.edge_fade.entry(id).or_insert(px as f32 / mean);
        }
        for (id, px) in std::mem::take(&mut self.legacy_group_feather) {
            self.group_edge_fade.entry(id).or_insert(px as f32 / mean);
        }
    }
}

impl Default for IdentityFile {
    fn default() -> Self {
        Self {
            version: IDENTITY_VERSION,
            groups: BTreeMap::new(),
            labels: BTreeMap::new(),
            edge_fade: BTreeMap::new(),
            group_edge_fade: BTreeMap::new(),
            legacy_feather: BTreeMap::new(),
            legacy_group_feather: BTreeMap::new(),
        }
    }
}

pub fn identity_path(pack_dir: &Path) -> PathBuf {
    pack_dir.join("identity.json")
}

/// Per-region spatial identity in uv space (§5.2). Sourced from the manifest
/// (`wzrd.pack` writes pixel-space `bbox`/`centroid`) or computed from
/// the mask bytes at load when the manifest omits them — computed here
/// because `mask_atlas` is dropped after GPU upload.
#[derive(Debug, Clone, Copy)]
pub struct RegionGeom {
    /// Weighted mask centroid, uv space.
    pub centroid_uv: [f32; 2],
    /// (min_x, min_y, max_x, max_y), uv space, max-exclusive like the
    /// manifest's pixel bbox.
    pub bbox_uv: [f32; 4],
    /// C4 `source_box` in uv, when the manifest carries a valid one.
    pub source_box_uv: Option<[f32; 4]>,
    /// Box of every **non-zero** mask texel (uv, max-exclusive) — always
    /// measured from the mask bytes, never from the manifest, because
    /// `bbox` is thresholded at 128 and a soft edge reaches past it. The
    /// compositor scissors the region's pass to this box (padded for the
    /// linear mask filter): outside it the mask samples exactly 0. An
    /// all-zero mask has a zero-area box (the pass draws nothing).
    pub support_uv: [f32; 4],
}

impl RegionGeom {
    /// Where a `placement: "region"` image lands: the padded source box,
    /// else the tight bbox.
    pub fn region_box_uv(&self) -> [f32; 4] {
        self.source_box_uv.unwrap_or(self.bbox_uv)
    }
}

/// The aspects a generator can render at, in `wzrd/utils.py::NANO_BANANA_SIZES`
/// order (the order decides ties). [`native_aspect_box`] uses them.
const NANO_BANANA_SIZES: [(i64, i64); 10] = [
    (1024, 1024),
    (848, 1264),
    (1264, 848),
    (896, 1200),
    (1200, 896),
    (928, 1152),
    (1152, 928),
    (768, 1376),
    (1376, 768),
    (1584, 672),
];

/// Pad a pixel box, centred, to the closest generator-native aspect (the first
/// size that adds the fewest pixels) so a render at that size fills it. May
/// reach past the canvas. Implemented twice: Python's `provenance.groups` must
/// agree, including the f64 aspect compare and the shared test vectors.
pub fn native_aspect_box(union: [i32; 4]) -> [i32; 4] {
    let [x0, y0, x1, y1] = union.map(i64::from);
    let (w, h) = (x1 - x0, y1 - y0);
    if w <= 0 || h <= 0 {
        return union;
    }
    let mut best: Option<(i64, i64, i64)> = None;
    for (aw, ah) in NANO_BANANA_SIZES {
        let (nw, nh) = if w as f64 / h as f64 >= aw as f64 / ah as f64 {
            (w, (w * ah + aw - 1) / aw)
        } else {
            ((h * aw + ah - 1) / ah, h)
        };
        let padding = nw * nh - w * h;
        if best.map_or(true, |(p, ..)| padding < p) {
            best = Some((padding, nw, nh));
        }
    }
    let (_, nw, nh) = best.expect("the size table is not empty");
    let (bx, by) = (x0 - (nw - w) / 2, y0 - (nh - h) / 2);
    [bx, by, bx + nw, by + nh].map(|v| v as i32)
}

/// In-memory pack ready for upload to the GPU.
pub struct LoadedPack {
    /// Where the pack was loaded from — kept for hot-reload diagnostics.
    #[allow(dead_code)]
    pub pack_dir: PathBuf,
    pub manifest: PackManifest,
    /// One contiguous `width*height*atlas_layers` R8 buffer, slice-major: the
    /// regions' slices, then the edge-faded group slices. Owns the
    /// mask bytes only until [`crate::gpu::GpuContext::new`] uploads them to
    /// the `Texture2DArray<R8>` — at that point the caller is expected to
    /// drop the Vec (the GPU has the canonical copy), as
    /// `Core::adopt_gpu` does.
    pub mask_atlas: Vec<u8>,
    pub atlas_width: u32,
    pub atlas_height: u32,
    pub region_count: u32,
    /// The edge-fade slices the atlas holds now ([`crate::feather`]): the last
    /// bake that landed, so a plan and the texture it reads always agree.
    pub feather: FeatherLayout,
    /// What each faded slice was baked from: what the next bake can skip.
    pub feather_baked: HashMap<u32, Slot>,
    /// Slice-indexed spatial identity (parallel to `manifest.regions`).
    pub geoms: Vec<RegionGeom>,
    /// Sum of each slice's mask values (parallel to `manifest.regions`): how
    /// much of a merged surface a member is, measured here because
    /// `mask_atlas` is dropped after GPU upload and `area_px` is optional.
    pub mask_weights: Vec<f64>,
    /// Where the projector's light can land: the union of every mask on a
    /// [`COVERAGE_GRID`]² uv grid, row-major. The preview's wall model reads the
    /// photo's brightness under it (`GpuContext::set_surface_photo`). Kept here
    /// for the same reason as `mask_weights`.
    pub coverage: Vec<u8>,
    /// Map from semantic id → slice index.
    pub id_to_slice: HashMap<String, u32>,
    /// Map from group id → list of slice indices. Built from the **merged**
    /// group view (§5.13: identity sidecar over pack manifest).
    pub group_to_slices: HashMap<String, Vec<u32>>,
    /// §5.13 identity sidecar contents (empty when no `identity.json`).
    pub identity: IdentityFile,
    /// Merged group view: pack manifest groups (with folded tags) and identity
    /// groups laid over them (same id replaces, new ids append). Empty groups
    /// never get here. What `pack.info` and selector resolution see.
    pub merged_groups: Vec<GroupEntry>,
}

impl LoadedPack {
    pub fn load(pack_dir: &Path) -> Result<Self> {
        // `pack.json` is the canonical manifest name; we also accept the
        // legacy `scene.json` (Phase 1/2 wrote it under that name and shared
        // the filename with the runtime control file, which was a footgun —
        // see architecture review v1 issue #5).
        let manifest_path = pack_dir.join("pack.json");
        let raw = if manifest_path.exists() {
            fs::read_to_string(&manifest_path)
                .with_context(|| format!("reading pack manifest {}", manifest_path.display()))?
        } else {
            let legacy = pack_dir.join("scene.json");
            if legacy.exists() {
                log::warn!(
                    "pack at {} uses legacy `scene.json` manifest name; \
                     rename to `pack.json` (this fallback will be removed in a future build)",
                    pack_dir.display()
                );
                fs::read_to_string(&legacy)
                    .with_context(|| format!("reading legacy pack manifest {}", legacy.display()))?
            } else {
                bail!(
                    "no pack manifest found in {} (expected pack.json)",
                    pack_dir.display()
                );
            }
        };
        let mut manifest: PackManifest = serde_json::from_str(&raw)
            .with_context(|| format!("parsing pack manifest under {}", pack_dir.display()))?;

        if manifest.version != PACK_VERSION {
            bail!(
                "pack version {} unsupported (this build expects {})",
                manifest.version,
                PACK_VERSION
            );
        }
        if manifest.regions.is_empty() {
            bail!("pack at {} has no regions", pack_dir.display());
        }
        if manifest.regions.len() > MAX_REGIONS {
            bail!(
                "pack has {} regions but the Texture2DArray cap is {} (D4)",
                manifest.regions.len(),
                MAX_REGIONS
            );
        }
        let [pw, ph] = manifest.projector_resolution;
        if pw == 0 || ph == 0 {
            bail!("projector_resolution must be non-zero, got {pw}x{ph}");
        }

        // Check duplicate ids up-front for a clean error rather than HashMap
        // silently overwriting.
        let mut seen: HashSet<&str> = HashSet::new();
        for region in &manifest.regions {
            if !seen.insert(region.id.as_str()) {
                bail!("duplicate region id {:?} in pack manifest", region.id);
            }
        }

        let region_count = manifest.regions.len() as u32;
        let slice_pixels = (pw as usize) * (ph as usize);
        let mut atlas = vec![0u8; slice_pixels * manifest.regions.len()];
        let mut geoms: Vec<RegionGeom> = Vec::with_capacity(manifest.regions.len());
        let mut id_to_slice: HashMap<String, u32> = HashMap::new();
        let mut mask_weights: Vec<f64> = Vec::with_capacity(manifest.regions.len());
        let mut coverage = vec![0u8; COVERAGE_GRID * COVERAGE_GRID];

        for (idx, region) in manifest.regions.iter().enumerate() {
            let mask_path = pack_dir.join(&region.mask);
            let img = image::open(&mask_path)
                .with_context(|| format!("opening mask {}", mask_path.display()))?
                .into_luma8();
            if img.width() != pw || img.height() != ph {
                bail!(
                    "mask {} is {}x{} but projector_resolution is {}x{} — \
                     all masks must share the projector resolution (D4)",
                    mask_path.display(),
                    img.width(),
                    img.height(),
                    pw,
                    ph
                );
            }
            let offset = idx * slice_pixels;
            let slice = &mut atlas[offset..offset + slice_pixels];
            slice.copy_from_slice(img.as_raw());
            let slice = &*slice;

            let mut geom = match (region.bbox, region.centroid) {
                (Some(b), Some(c)) => RegionGeom {
                    centroid_uv: [c[0] / pw as f32, c[1] / ph as f32],
                    bbox_uv: box_uv(b, pw, ph),
                    source_box_uv: None,
                    support_uv: FULL_UV,
                },
                _ => geom_from_mask(slice, pw, ph),
            };
            geom.support_uv = support_uv(slice, pw, ph);
            geom.source_box_uv = region.valid_source_box().map(|b| box_uv(b, pw, ph));
            if let (Some(b), None) = (region.source_box, geom.source_box_uv) {
                // Lenient: a malformed box is an authoring bug, but not one
                // worth refusing a show over — region clips fall back to bbox.
                log::warn!("region {:?}: source_box {b:?} is empty or inverted — region clips use its bbox", region.id);
            }
            geoms.push(geom);
            mask_weights.push(slice.iter().map(|&v| v as u64).sum::<u64>() as f64);
            add_coverage(&mut coverage, slice, pw as usize, ph as usize);

            id_to_slice.insert(region.id.clone(), idx as u32);
        }

        // Pack-manifest groups are machine-authored — strict.
        for group in &manifest.groups {
            for member in &group.members {
                if !id_to_slice.contains_key(member) {
                    bail!(
                        "group {:?} references unknown region id {:?}",
                        group.id,
                        member
                    );
                }
            }
        }

        fold_tags_into_groups(&mut manifest);

        // §5.13 identity sidecar — human-authored, loaded leniently: a stale
        // entry (region id gone after a re-segmentation) warns and is skipped
        // rather than refusing to boot.
        let mut identity = match load_identity(&identity_path(pack_dir)) {
            Ok(i) => i,
            Err(err) => {
                log::warn!(
                    "ignoring identity sidecar {}: {err:#}",
                    identity_path(pack_dir).display()
                );
                IdentityFile::default()
            }
        };
        identity.adopt_pixel_fades(pw, ph);

        let mut pack = Self {
            pack_dir: pack_dir.to_path_buf(),
            manifest,
            mask_atlas: atlas,
            atlas_width: pw,
            atlas_height: ph,
            region_count,
            feather: FeatherLayout::default(),
            feather_baked: HashMap::new(),
            geoms,
            mask_weights,
            coverage,
            id_to_slice,
            group_to_slices: HashMap::new(),
            identity,
            merged_groups: Vec::new(),
        };
        pack.recompute_identity_merge();
        pack.bake_feather_into_atlas()?;
        Ok(pack)
    }

    /// Boot's bake: every fade into the CPU atlas, before it goes to the GPU.
    fn bake_feather_into_atlas(&mut self) -> Result<()> {
        let layout = self.feather_layout();
        let slots = layout.changes(&HashMap::new(), self.region_count);
        let (w, h) = (self.atlas_width as usize, self.atlas_height as usize);
        let raw = &self.mask_atlas;
        let slices = crate::feather::bake_slots(&slots, w, h, &mut |s| {
            Ok(raw[s as usize * w * h..(s as usize + 1) * w * h].to_vec())
        })?;
        self.mask_atlas.resize(layout.layers as usize * w * h, 0);
        for (out, bytes) in slices {
            self.mask_atlas[out as usize * w * h..(out as usize + 1) * w * h].copy_from_slice(&bytes);
        }
        self.feather_commit(layout, slots);
        Ok(())
    }

    /// The atlas layout `identity.json` asks for right now.
    pub fn feather_layout(&self) -> FeatherLayout {
        let in_px = |fades: &BTreeMap<String, f32>| -> BTreeMap<String, u32> {
            fades
                .iter()
                .map(|(id, &f)| (id.clone(), crate::feather::fade_px(f, self.atlas_width, self.atlas_height)))
                .collect()
        };
        FeatherLayout::new(
            &self.id_to_slice,
            &self.group_to_slices,
            &in_px(&self.identity.edge_fade),
            &in_px(&self.identity.group_edge_fade),
            self.region_count,
            MAX_REGIONS as u32,
        )
    }

    /// `applied` has landed in the atlas: passes may now draw from `layout`.
    pub fn feather_commit(&mut self, layout: FeatherLayout, applied: Vec<Slot>) {
        for slot in applied {
            if slot.px == 0 {
                self.feather_baked.remove(&slot.out);
            } else {
                self.feather_baked.insert(slot.out, slot);
            }
        }
        self.feather_baked.retain(|out, _| *out < layout.layers);
        self.feather = layout;
    }

    /// Each region's mask file, by slice.
    pub fn mask_paths(&self) -> Vec<PathBuf> {
        self.manifest.regions.iter().map(|r| self.pack_dir.join(&r.mask)).collect()
    }

    /// Slices of the atlas now in use.
    pub fn atlas_layers(&self) -> u32 {
        self.feather.layers.max(self.region_count)
    }

    /// Per-key delta into the fades, as fractions of `mean(width, height)`
    /// (`None` or 0 = hard edges). Strict like [`Self::apply_identity_delta`],
    /// and a value past [`crate::feather::MAX_FADE`] is refused: it can only be
    /// a caller still sending pixels.
    pub fn apply_edge_fade_delta(
        &mut self,
        regions: Option<BTreeMap<String, Option<f32>>>,
        groups: Option<BTreeMap<String, Option<f32>>>,
    ) -> Result<String> {
        let check = |what: &str, id: &str, f: f32| -> Result<()> {
            if !f.is_finite() || !(0.0..=crate::feather::MAX_FADE).contains(&f) {
                bail!(
                    "edge fade {f} for {what} {id:?} must be between 0 and {}: \
                     a fraction of mean(width, height), not pixels",
                    crate::feather::MAX_FADE
                );
            }
            Ok(())
        };
        let mut summary = Vec::new();
        for (id, fade) in regions.into_iter().flatten() {
            if !self.id_to_slice.contains_key(&id) {
                bail!("unknown region id {id:?} in edge_fade");
            }
            check("region", &id, fade.unwrap_or(0.0))?;
            summary.push(format!("edge fade {id}={}", fade.unwrap_or(0.0)));
            match fade.filter(|&v| v > 0.0) {
                Some(v) => self.identity.edge_fade.insert(id, v),
                None => self.identity.edge_fade.remove(&id),
            };
        }
        for (id, fade) in groups.into_iter().flatten() {
            if !self.group_to_slices.contains_key(&id) {
                bail!("unknown group id {id:?} in group_edge_fade");
            }
            check("group", &id, fade.unwrap_or(0.0))?;
            summary.push(format!("edge fade group:{id}={}", fade.unwrap_or(0.0)));
            match fade.filter(|&v| v > 0.0) {
                Some(v) => self.identity.group_edge_fade.insert(id, v),
                None => self.identity.group_edge_fade.remove(&id),
            };
        }
        Ok(summary.join(", "))
    }

    /// Rebuild `merged_groups` + `group_to_slices` from the pack manifest
    /// with the identity sidecar laid over it. A group left empty (a
    /// tombstone, every member gone) doesn't exist. Lenient: identity entries
    /// referencing unknown region ids warn and drop (stale sidecar after a
    /// re-shoot must not take the engine down) — the strict validation for
    /// *new* writes lives in [`LoadedPack::apply_identity_delta`].
    pub fn recompute_identity_merge(&mut self) {
        let mut merged: Vec<GroupEntry> = self.manifest.groups.clone();
        for (gid, members) in &self.identity.groups {
            let valid: Vec<String> = members
                .iter()
                .filter(|m| {
                    let known = self.id_to_slice.contains_key(m.as_str());
                    if !known {
                        log::warn!(
                            "identity.json group {:?} references unknown region id {:?} — skipped",
                            gid,
                            m
                        );
                    }
                    known
                })
                .cloned()
                .collect();
            match merged.iter_mut().find(|g| &g.id == gid) {
                Some(g) => g.members = valid,
                None => merged.push(GroupEntry {
                    id: gid.clone(),
                    members: valid,
                }),
            }
        }
        merged.retain(|g| !g.members.is_empty());
        for id in self.identity.labels.keys() {
            if !self.id_to_slice.contains_key(id.as_str()) {
                log::warn!(
                    "identity.json labels unknown region id {:?} — skipped",
                    id
                );
            }
        }

        let mut group_to_slices: HashMap<String, Vec<u32>> = HashMap::new();
        for group in &merged {
            let slices = group
                .members
                .iter()
                .filter_map(|m| self.id_to_slice.get(m).copied())
                .collect();
            group_to_slices.insert(group.id.clone(), slices);
        }
        self.merged_groups = merged;
        self.group_to_slices = group_to_slices;
    }

    /// Where `slice`'s clips are placed, in pack pixels: its valid `source_box`,
    /// else the bbox placement falls back to.
    fn placement_box_px(&self, slice: usize) -> [i32; 4] {
        self.manifest.regions[slice].valid_source_box().unwrap_or_else(|| {
            let [x0, y0, x1, y1] = self.geoms[slice].bbox_uv;
            let (w, h) = (self.atlas_width as f32, self.atlas_height as f32);
            [x0 * w, y0 * h, x1 * w, y1 * h].map(|v| v.round() as i32)
        })
    }

    /// A set of slices' shared clip box, in pack pixels: the union of their
    /// placement boxes padded by [`native_aspect_box`], so a render made for
    /// the set fills it.
    pub fn group_box(&self, slices: &[u32]) -> [i32; 4] {
        let union = slices
            .iter()
            .map(|&s| self.placement_box_px(s as usize))
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
            .unwrap_or([0; 4]);
        native_aspect_box(union)
    }

    /// [`Self::group_box`] in uv.
    pub fn group_box_uv(&self, slices: &[u32]) -> [f32; 4] {
        box_uv(self.group_box(slices), self.atlas_width, self.atlas_height)
    }

    /// Effective human label for the region at `slice`: identity sidecar
    /// override first, pack manifest `label` second.
    pub fn merged_label(&self, slice: usize) -> Option<String> {
        let region = self.manifest.regions.get(slice)?;
        self.identity
            .labels
            .get(&region.id)
            .cloned()
            .or_else(|| region.label.clone())
    }

    /// §5.13 `identity.setGroups` — merge a delta into the identity sidecar.
    /// Per-key semantics: `Some(members)` sets that group / label,
    /// `None` (JSON `null`) removes it; empty member lists also remove the
    /// group. Removing a group the manifest has (declared or a folded tag)
    /// stores a `[]` tombstone so it stays gone. Strict: unknown region ids are
    /// prescriptive errors (this is the agent/UI self-correction surface).
    /// Returns a one-line change summary.
    pub fn apply_identity_delta(
        &mut self,
        groups: Option<BTreeMap<String, Option<Vec<String>>>>,
        labels: Option<BTreeMap<String, Option<String>>>,
    ) -> Result<String> {
        let known_ids = || -> Vec<&str> {
            self.manifest.regions.iter().map(|l| l.id.as_str()).collect()
        };
        let mut summary: Vec<String> = Vec::new();
        if let Some(groups) = groups {
            for (gid, members) in groups {
                match members {
                    Some(members) if !members.is_empty() => {
                        for m in &members {
                            if !self.id_to_slice.contains_key(m.as_str()) {
                                bail!(
                                    "unknown region id {:?} in group {:?}; region ids: {:?}",
                                    m,
                                    gid,
                                    known_ids()
                                );
                            }
                        }
                        summary.push(format!("group {gid}({})", members.len()));
                        self.identity.groups.insert(gid, members);
                    }
                    _ => {
                        if self.group_to_slices.contains_key(&gid) {
                            summary.push(format!("-group {gid}"));
                        }
                        self.identity.group_edge_fade.remove(&gid);
                        if self.manifest.groups.iter().any(|g| g.id == gid) {
                            self.identity.groups.insert(gid, Vec::new());
                        } else {
                            self.identity.groups.remove(&gid);
                        }
                    }
                }
            }
        }
        if let Some(labels) = labels {
            for (id, label) in labels {
                if !self.id_to_slice.contains_key(id.as_str()) {
                    bail!(
                        "unknown region id {:?} in labels; region ids: {:?}",
                        id,
                        known_ids()
                    );
                }
                match label {
                    Some(label) if !label.trim().is_empty() => {
                        summary.push(format!("label {id}={label:?}"));
                        self.identity.labels.insert(id, label);
                    }
                    _ => {
                        if self.identity.labels.remove(&id).is_some() {
                            summary.push(format!("-label {id}"));
                        }
                    }
                }
            }
        }
        self.recompute_identity_merge();
        Ok(if summary.is_empty() {
            "no-op".to_string()
        } else {
            summary.join(", ")
        })
    }

    /// Write the identity sidecar atomically (temp + rename, mirroring the
    /// session sidecar). Not its only writer: the hub's pack rebuild
    /// (`wzrd_mcp/tools.py`) writes it too, and the app's autosave restores it.
    pub fn save_identity(&self) -> Result<PathBuf> {
        let path = identity_path(&self.pack_dir);
        let raw = serde_json::to_vec_pretty(&self.identity).context("serializing identity")?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, &raw).with_context(|| format!("writing {}", tmp.display()))?;
        fs::rename(&tmp, &path)
            .with_context(|| format!("renaming into {}", path.display()))?;
        Ok(path)
    }
}

/// A tag is membership of the group of that id: union each region's tags into
/// the manifest's groups, declared groups first, then new ids as first seen.
fn fold_tags_into_groups(manifest: &mut PackManifest) {
    let PackManifest { regions, groups, .. } = manifest;
    for region in regions.iter() {
        for tag in &region.tags {
            let at = groups.iter().position(|g| g.id == *tag).unwrap_or_else(|| {
                groups.push(GroupEntry { id: tag.clone(), members: Vec::new() });
                groups.len() - 1
            });
            if !groups[at].members.contains(&region.id) {
                groups[at].members.push(region.id.clone());
            }
        }
    }
}

fn load_identity(path: &Path) -> Result<IdentityFile> {
    if !path.exists() {
        return Ok(IdentityFile::default());
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let file: IdentityFile =
        serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    if file.version != IDENTITY_VERSION {
        bail!(
            "identity.json version {} unsupported (this build expects {})",
            file.version,
            IDENTITY_VERSION
        );
    }
    Ok(file)
}

/// Pixel-space `[x0, y0, x1, y1]` → uv.
fn box_uv(b: [i32; 4], pw: u32, ph: u32) -> [f32; 4] {
    [
        b[0] as f32 / pw as f32,
        b[1] as f32 / ph as f32,
        b[2] as f32 / pw as f32,
        b[3] as f32 / ph as f32,
    ]
}

/// Mirror of `wzrd.pack._bbox_and_centroid`: bbox on the thresholded
/// binary mask (>=128), centroid weighted by pixel value (stabler for soft
/// masks). Empty mask falls back to full-frame bbox + center, like Python.
fn geom_from_mask(mask: &[u8], width: u32, height: u32) -> RegionGeom {
    let (w, h) = (width as usize, height as usize);
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let (mut wsum, mut cx, mut cy) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        for (x, &v) in row.iter().enumerate() {
            if v >= 128 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
            if v > 0 {
                let wgt = v as f64;
                wsum += wgt;
                cx += x as f64 * wgt;
                cy += y as f64 * wgt;
            }
        }
    }
    if x0 == usize::MAX || wsum == 0.0 {
        return RegionGeom {
            centroid_uv: [0.5, 0.5],
            bbox_uv: [0.0, 0.0, 1.0, 1.0],
            source_box_uv: None,
            support_uv: FULL_UV,
        };
    }
    RegionGeom {
        centroid_uv: [
            (cx / wsum / width as f64) as f32,
            (cy / wsum / height as f64) as f32,
        ],
        bbox_uv: [
            x0 as f32 / width as f32,
            y0 as f32 / height as f32,
            x1 as f32 / width as f32,
            y1 as f32 / height as f32,
        ],
        source_box_uv: None,
        support_uv: FULL_UV,
    }
}

/// The whole canvas in uv — the "no bound known" support.
pub const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// Merge one mask slice into `coverage` (see [`LoadedPack::coverage`]).
pub(crate) fn add_coverage(coverage: &mut [u8], mask: &[u8], width: usize, height: usize) {
    for (i, cell) in coverage.iter_mut().enumerate() {
        let x = (i % COVERAGE_GRID) * width / COVERAGE_GRID;
        let y = (i / COVERAGE_GRID) * height / COVERAGE_GRID;
        *cell = (*cell).max(mask[y * width + x]);
    }
}

/// Box of every non-zero texel in one mask slice, uv, max-exclusive; a
/// zero-area box for an all-zero mask. See [`RegionGeom::support_uv`].
fn support_uv(mask: &[u8], width: u32, height: u32) -> [f32; 4] {
    let w = width as usize;
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (y, row) in mask.chunks_exact(w).enumerate() {
        // Rows are mostly zero: find the first/last lit texel, skip the rest.
        let Some(first) = row.iter().position(|&v| v > 0) else {
            continue;
        };
        let last = row.iter().rposition(|&v| v > 0).unwrap_or(first);
        x0 = x0.min(first);
        x1 = x1.max(last + 1);
        y0 = y0.min(y);
        y1 = y + 1;
    }
    if x0 == usize::MAX {
        return [0.0; 4];
    }
    [
        x0 as f32 / width as f32,
        y0 as f32 / height as f32,
        x1 as f32 / width as f32,
        y1 as f32 / height as f32,
    ]
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A pack on disk with one fully lit mask per region, loaded. Returns its
    /// folder for the caller to remove.
    pub(crate) fn fixture_pack(name: &str, manifest: serde_json::Value) -> (PathBuf, LoadedPack) {
        let dir = std::env::temp_dir().join(format!("wzrd-pack-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let [w, h] = [&manifest["projector_resolution"][0], &manifest["projector_resolution"][1]]
            .map(|v| v.as_u64().unwrap() as u32);
        let regions = manifest.get("regions").or_else(|| manifest.get("layers")).unwrap();
        for region in regions.as_array().unwrap() {
            image::GrayImage::from_pixel(w, h, image::Luma([255]))
                .save(dir.join(region["mask"].as_str().unwrap()))
                .unwrap();
        }
        std::fs::write(dir.join("pack.json"), manifest.to_string()).unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        (dir, pack)
    }

    /// Old pack files load forever: `layers` reads as `regions`. `layer_count`
    /// was never read (the engine counts the list), so it needs no serde alias:
    /// this pins that a file carrying it, under either spelling, still loads.
    #[test]
    fn old_and_new_pack_keys_load_the_same_regions() {
        for (list, count) in [("layers", "layer_count"), ("regions", "region_count")] {
            let (dir, pack) = fixture_pack(
                &format!("keys-{list}"),
                serde_json::json!({
                    "version": 1, "projector_resolution": [8, 4],
                    list: [{ "id": "a", "mask": "a.png" }, { "id": "b", "mask": "b.png" }],
                    count: 2
                }),
            );
            std::fs::remove_dir_all(dir).ok();
            assert_eq!(pack.region_count, 2, "{list}");
            assert_eq!(pack.manifest.regions[1].id, "b", "{list}");
        }
    }

    /// The box-rule vectors shared with Python (`test.py`): both languages
    /// assert them, so the two implementations can't drift.
    #[test]
    fn native_aspect_box_matches_the_shared_vectors() {
        for (union, expected) in [
            ([100, 100, 300, 200], [100, 94, 300, 206]),
            ([0, 0, 1376, 768], [0, 0, 1376, 768]),
            ([10, 20, 110, 520], [-80, 20, 200, 520]),
            ([-40, 50, 900, 130], [-40, -109, 900, 290]),
            ([200, 200, 333, 333], [200, 200, 333, 333]),
        ] {
            assert_eq!(native_aspect_box(union), expected, "union {union:?}");
        }
    }

    /// A group's box unions each member's `source_box`, else its `bbox` (also
    /// when the `source_box` is malformed), before the aspect padding.
    #[test]
    fn group_box_unions_placement_boxes_with_bbox_fallback() {
        let (dir, pack) = fixture_pack(
            "group-box",
            serde_json::json!({
                "version": 1, "projector_resolution": [1376, 768],
                "regions": [
                    { "id": "a", "mask": "a.png", "bbox": [120, 120, 140, 140], "centroid": [130, 130],
                      "source_box": [100, 100, 200, 200] },
                    { "id": "b", "mask": "b.png", "bbox": [250, 110, 300, 190], "centroid": [275, 150] },
                    { "id": "c", "mask": "c.png", "bbox": [150, 120, 160, 130], "centroid": [155, 125],
                      "source_box": [900, 900, 10, 10] }
                ],
                "groups": [{ "id": "g", "members": ["a", "b", "c"] }]
            }),
        );
        std::fs::remove_dir_all(dir).ok();
        // Union [100, 100, 300, 200] → the first shared vector.
        assert_eq!(pack.group_box(&pack.group_to_slices["g"]), [100, 94, 300, 206]);
        assert_eq!(
            pack.group_box_uv(&[0]),
            [100.0 / 1376.0, 100.0 / 768.0, 200.0 / 1376.0, 200.0 / 768.0]
        );
    }

    /// G1: tags become groups, unioned with a pack group of the same id.
    #[test]
    fn tags_fold_into_groups_unioned_with_declared_ones() {
        let (dir, pack) = fixture_pack(
            "fold",
            serde_json::json!({
                "version": 1, "projector_resolution": [8, 4],
                "regions": [
                    { "id": "a", "mask": "a.png", "tags": ["both", "only_tag"] },
                    { "id": "b", "mask": "b.png", "tags": ["both"] },
                    { "id": "c", "mask": "c.png" }
                ],
                "groups": [{ "id": "both", "members": ["c", "b"] }]
            }),
        );
        std::fs::remove_dir_all(dir).ok();
        let members = |id: &str| {
            pack.merged_groups.iter().find(|g| g.id == id).unwrap().members.clone()
        };
        assert_eq!(members("both"), ["c", "b", "a"]);
        assert_eq!(members("only_tag"), ["a"]);
    }

    /// G3: a deleted manifest group or folded tag stays gone across a reload
    /// (a `[]` tombstone), can be re-created, and a group only the sidecar
    /// held leaves no trace.
    #[test]
    fn removing_a_manifest_group_leaves_a_tombstone_that_survives_reload() {
        let (dir, mut pack) = fixture_pack(
            "tombstone",
            serde_json::json!({
                "version": 1, "projector_resolution": [8, 4],
                "regions": [
                    { "id": "a", "mask": "a.png", "tags": ["tag"] },
                    { "id": "b", "mask": "b.png" }
                ],
                "groups": [{ "id": "declared", "members": ["a", "b"] }]
            }),
        );
        let delta = |pairs: &[(&str, Option<Vec<String>>)]| {
            Some(pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<BTreeMap<_, _>>())
        };
        pack.apply_identity_delta(
            delta(&[("mine", Some(vec!["a".into()])), ("declared", None), ("tag", Some(vec![]))]),
            None,
        )
        .unwrap();
        pack.apply_identity_delta(delta(&[("mine", None)]), None).unwrap();
        pack.save_identity().unwrap();

        let stored: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(identity_path(&dir)).unwrap()).unwrap();
        assert_eq!(stored["groups"], serde_json::json!({ "declared": [], "tag": [] }));
        let reloaded = LoadedPack::load(&dir).unwrap();
        assert!(reloaded.merged_groups.is_empty(), "{:?}", reloaded.merged_groups);
        assert!(reloaded.group_to_slices.is_empty());

        // Setting members again brings it back.
        pack.apply_identity_delta(delta(&[("declared", Some(vec!["b".into()]))]), None).unwrap();
        assert_eq!(pack.group_to_slices["declared"], vec![1]);
        std::fs::remove_dir_all(dir).ok();
    }

    /// C4: a valid `source_box` becomes the region placement rect; an
    /// inverted one is dropped (warned) and region clips fall back to bbox.
    #[test]
    fn source_box_loads_as_region_box_with_bbox_fallback() {
        let dir = std::env::temp_dir().join(format!("wzrd-pack-test-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("masks")).unwrap();
        for name in ["a", "b", "c"] {
            image::GrayImage::from_pixel(8, 4, image::Luma([255]))
                .save(dir.join(format!("masks/{name}.png")))
                .unwrap();
        }
        let manifest = serde_json::json!({
            "version": 1,
            "projector_resolution": [8, 4],
            "regions": [
                { "id": "a", "mask": "masks/a.png", "bbox": [2, 1, 4, 3], "centroid": [3, 2],
                  "source_box": [0, 0, 6, 4] },
                { "id": "b", "mask": "masks/b.png", "bbox": [2, 1, 4, 3], "centroid": [3, 2],
                  "source_box": [6, 0, 2, 4] },
                { "id": "c", "mask": "masks/c.png", "bbox": [2, 1, 4, 3], "centroid": [3, 2] }
            ]
        });
        std::fs::write(dir.join("pack.json"), manifest.to_string()).unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(pack.geoms[0].region_box_uv(), [0.0, 0.0, 0.75, 1.0]);
        assert_eq!(pack.geoms[1].source_box_uv, None);
        assert_eq!(pack.geoms[1].region_box_uv(), [0.25, 0.25, 0.5, 0.75]);
        assert_eq!(pack.geoms[2].region_box_uv(), [0.25, 0.25, 0.5, 0.75]);
    }

    #[test]
    fn geom_from_mask_finds_bbox_and_centroid() {
        // 4x4, a single full-intensity pixel at (2, 1).
        let mut mask = vec![0u8; 16];
        mask[1 * 4 + 2] = 255;
        let g = geom_from_mask(&mask, 4, 4);
        assert_eq!(g.bbox_uv, [0.5, 0.25, 0.75, 0.5]);
        assert!((g.centroid_uv[0] - 0.5).abs() < 1e-6);
        assert!((g.centroid_uv[1] - 0.25).abs() < 1e-6);
    }

    /// The scissor box counts every non-zero texel, not the >=128 bbox: a
    /// soft edge past the thresholded bbox must stay inside it.
    /// Edge fades survive a restart, reject unknown ids and pixel-sized values,
    /// and a removed group takes its fade with it.
    #[test]
    fn edge_fade_delta_persists_with_identity() {
        let mut pack = test_pack();
        let one = |k: &str, v| Some([(k.to_string(), v)].into_iter().collect::<BTreeMap<_, _>>());
        let dir = std::env::temp_dir().join(format!("wzrd-feather-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        pack.pack_dir = dir.clone();

        pack.apply_edge_fade_delta(one("a", Some(0.1)), one("packgroup", Some(0.2))).unwrap();
        assert!(pack.apply_edge_fade_delta(one("nope", Some(0.1)), None).is_err());
        assert!(pack.apply_edge_fade_delta(None, one("nope", Some(0.1))).is_err());
        assert!(pack.apply_edge_fade_delta(one("a", Some(16.0)), None).is_err(), "pixels");
        assert_eq!(pack.identity.edge_fade["a"], 0.1);
        pack.save_identity().unwrap();
        let back = load_identity(&identity_path(&dir)).unwrap();
        assert_eq!((back.edge_fade["a"], back.group_edge_fade["packgroup"]), (0.1, 0.2));

        let mut delta = BTreeMap::new();
        delta.insert("packgroup".to_string(), None);
        pack.apply_identity_delta(Some(delta), None).unwrap();
        assert!(pack.identity.group_edge_fade.is_empty());
        pack.apply_edge_fade_delta(one("a", Some(0.0)), None).unwrap();
        assert!(pack.identity.edge_fade.is_empty(), "0 means hard edges: nothing stored");
        fs::remove_dir_all(&dir).ok();
    }

    /// A show saved with pixel fades looks the same after the move to fractions,
    /// and the next write leaves only the new keys.
    #[test]
    fn pixel_fades_in_old_identity_files_become_fractions() {
        let mut file: IdentityFile =
            serde_json::from_str(r#"{"version":1,"feather":{"a":16,"b":8},"group_feather":{"g":32},"edge_fade":{"b":0.5}}"#).unwrap();
        file.adopt_pixel_fades(1376, 768);
        let (a, g) = (file.edge_fade["a"], file.group_edge_fade["g"]);
        assert_eq!(crate::feather::fade_px(a, 1376, 768), 16);
        assert_eq!(crate::feather::fade_px(g, 1376, 768), 32);
        assert_eq!(file.edge_fade["b"], 0.5, "the new key wins");
        let saved = serde_json::to_value(&file).unwrap();
        assert!(saved.get("feather").is_none() && saved.get("group_feather").is_none(), "{saved}");
    }

    #[test]
    fn support_covers_soft_edges_and_empty_masks_have_none() {
        let mut mask = vec![0u8; 8 * 4];
        mask[1 * 8 + 2] = 255;
        mask[2 * 8 + 6] = 1; // faint tail outside the >=128 bbox
        assert_eq!(geom_from_mask(&mask, 8, 4).bbox_uv, [0.25, 0.25, 0.375, 0.5]);
        assert_eq!(support_uv(&mask, 8, 4), [0.25, 0.25, 0.875, 0.75]);
        assert_eq!(support_uv(&[0u8; 32], 8, 4), [0.0; 4]);
    }

    #[test]
    fn geom_from_mask_empty_falls_back_to_full_frame() {
        let g = geom_from_mask(&[0u8; 16], 4, 4);
        assert_eq!(g.centroid_uv, [0.5, 0.5]);
        assert_eq!(g.bbox_uv, [0.0, 0.0, 1.0, 1.0]);
    }

    /// Minimal in-memory pack for identity-merge tests (no masks touched).
    fn test_pack() -> LoadedPack {
        let manifest = PackManifest {
            version: PACK_VERSION,
            projector_resolution: [4, 4],
            source_capture: None,
            surface: None,
            surface_lit: None,
            regions: vec![
                RegionEntry {
                    id: "a".into(),
                    mask: "a.png".into(),
                    label: Some("packlabel-a".into()),
                    tags: vec![],
                    bbox: None,
                    source_box: None,
                    centroid: None,
                    area_px: None,
                    parent: None,
                    z: 0,
                },
                RegionEntry {
                    id: "b".into(),
                    mask: "b.png".into(),
                    label: None,
                    tags: vec![],
                    bbox: None,
                    source_box: None,
                    centroid: None,
                    area_px: None,
                    parent: None,
                    z: 0,
                },
            ],
            groups: vec![GroupEntry {
                id: "packgroup".into(),
                members: vec!["a".into()],
            }],
        };
        let mut id_to_slice = HashMap::new();
        id_to_slice.insert("a".to_string(), 0u32);
        id_to_slice.insert("b".to_string(), 1u32);
        let mut pack = LoadedPack {
            pack_dir: std::env::temp_dir().join(format!("wzrd-idpack-{}", std::process::id())),
            manifest,
            mask_atlas: Vec::new(),
            atlas_width: 4,
            atlas_height: 4,
            region_count: 2,
            feather: FeatherLayout::default(),
            feather_baked: HashMap::new(),
            geoms: Vec::new(),
            mask_weights: Vec::new(),
            coverage: Vec::new(),
            id_to_slice,
            group_to_slices: HashMap::new(),
            identity: IdentityFile::default(),
            merged_groups: Vec::new(),
        };
        pack.recompute_identity_merge();
        pack
    }

    #[test]
    fn identity_delta_merges_groups_and_labels() {
        let mut pack = test_pack();
        // Pack group visible before any identity overlay.
        assert_eq!(pack.group_to_slices["packgroup"], vec![0]);

        let mut groups = BTreeMap::new();
        groups.insert("canopy".to_string(), Some(vec!["a".into(), "b".into()]));
        // Identity group with the pack group's id replaces its membership.
        groups.insert("packgroup".to_string(), Some(vec!["b".into()]));
        let mut labels = BTreeMap::new();
        labels.insert("b".to_string(), Some("trunk".to_string()));
        pack.apply_identity_delta(Some(groups), Some(labels)).unwrap();

        assert_eq!(pack.group_to_slices["canopy"], vec![0, 1]);
        assert_eq!(pack.group_to_slices["packgroup"], vec![1]);
        assert_eq!(pack.merged_label(1), Some("trunk".to_string()));
        // Pack label survives where identity has no override.
        assert_eq!(pack.merged_label(0), Some("packlabel-a".to_string()));

        // Null removes the group outright (a pack group too: see the
        // tombstone test).
        let mut rm = BTreeMap::new();
        rm.insert("packgroup".to_string(), None);
        rm.insert("canopy".to_string(), None);
        pack.apply_identity_delta(Some(rm), None).unwrap();
        assert!(!pack.group_to_slices.contains_key("packgroup"));
        assert!(!pack.group_to_slices.contains_key("canopy"));
    }

    #[test]
    fn identity_delta_rejects_unknown_layer_ids() {
        let mut pack = test_pack();
        let mut groups = BTreeMap::new();
        groups.insert("g".to_string(), Some(vec!["nope".into()]));
        let err = pack.apply_identity_delta(Some(groups), None).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("unknown region id"), "{msg}");
        assert!(msg.contains("\"a\""), "prescriptive: lists known ids — {msg}");
    }

    #[test]
    fn identity_round_trips_through_disk() {
        let mut pack = test_pack();
        std::fs::create_dir_all(&pack.pack_dir).unwrap();
        let mut labels = BTreeMap::new();
        labels.insert("a".to_string(), Some("stam".to_string()));
        pack.apply_identity_delta(None, Some(labels)).unwrap();
        let path = pack.save_identity().unwrap();
        let loaded = load_identity(&path).unwrap();
        assert_eq!(loaded.labels.get("a"), Some(&"stam".to_string()));
        std::fs::remove_dir_all(&pack.pack_dir).ok();
    }
}
