//! Surface reads: what an effect can know about the wall it lights
//! (shader-memory decisions S1–S4; the WGSL contract is in
//! `shaders/effect_prelude.wgsl` and docs/reference/render-engine.md §2.4 "Surface reads").
//!
//! Three textures, once per process (both legs, every feed and the probe bind the
//! same ones through `gpu::layer_bind_group` and its siblings):
//!
//! - **The wall bundle** (binding 11, S1): `Rgba16Float` array, canvas size, full
//!   binomial mip chain. Layer 0 the lit crop, layer 1 the dark photo level-matched
//!   to it (the lit crop again without one), both linear and stored weighted
//!   (`rgb = v·w, a = w`, `w = 0.02 + 0.98 × region union`) so a blurred read is a
//!   normalized blur; layer 2 = (depth, structure tensor of the lit crop's log luma
//!   in doubled-angle form `(gxx − gyy, 2gxy, gxx + gyy)`), so its mips are the
//!   Gaussian-smoothed tensor at every scale; layer 3 = (relief, 0, 0, 0), the
//!   pack's signed fine relief (`relief.png`), zeros without one.
//! - **The conditioning maps** (binding 12, S2): `Rgba8Unorm` array, one layer per
//!   catalog index (`library/conditioning_maps.json`), loaded from the show's
//!   `conditioning/` folder by its index `maps.json` only when that names the pack
//!   the engine plays.
//! - **Region distance** (binding 13, S4): `R16Float` array at half the canvas, one
//!   slice per target shape (a region, or a merged layer's / stage's whole target),
//!   signed distance to the raw mask's edge in canvas heights.
//!
//! All decoding and baking runs off the render thread (one worker per job, like the
//! edge-fade bake); a finished job lands one texture layer per frame
//! ([`SurfaceGpu::poll`]) and the plans then re-point their bind groups. Offscreen
//! callers that build plans directly (tests) run with `async_loads` off: every
//! load happens inline. The bake is CPU work on purpose: it runs once per pack /
//! map set, a worker thread costs the wall nothing, and one downsample serves both
//! textures.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::SystemTime;

use anyhow::{Context, Result};
use crossbeam_channel::Receiver;
use serde::Deserialize;

use crate::pack::LoadedPack;

/// THE list of conditioning maps (frozen, append-only indices). `wzrd/conditioning.py`
/// reads the same file.
pub const CATALOG_JSON: &str = include_str!("../../library/conditioning_maps.json");
/// `<show>/conditioning/`, and the index the hub writes into it last.
pub const FOLDER: &str = "conditioning";
pub const INDEX_FILE: &str = "maps.json";
/// The pack's depth map, by convention rather than a `pack.json` field: show
/// setup adds it once its depth job lands, possibly after the pack was built,
/// and a plan build is the moment that notices (the manifest is read at boot).
pub const DEPTH_FILE: &str = "depth.png";
/// The pack's relief map, by the same convention as [`DEPTH_FILE`]: 16-bit grey,
/// signed (`u16 / 65535 · 2 − 1`, 32768 = flat), the wall's fine relief against a
/// local smooth base (+ proud of the wall, − recessed).
pub const RELIEF_FILE: &str = "relief.png";

pub const BUNDLE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const CONDITIONING_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const SDF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
const BUNDLE_LAYERS: u32 = 4;

#[derive(Debug, Deserialize)]
pub struct CatalogMap {
    pub id: String,
    pub index: u32,
    #[allow(dead_code)]
    pub what: String,
    #[serde(default)]
    pub retired: bool,
    /// `"show"`: a slot the show fills itself (`growth_show_<n>`), absent in most shows.
    #[serde(default)]
    pub source: Option<String>,
}

pub fn catalog() -> &'static [CatalogMap] {
    static CATALOG: LazyLock<Vec<CatalogMap>> =
        LazyLock::new(|| serde_json::from_str(CATALOG_JSON).expect("library/conditioning_maps.json parses"));
    &CATALOG
}

/// Layers the conditioning texture holds: one per catalog index.
pub fn catalog_layers() -> u32 {
    catalog().iter().map(|m| m.index + 1).max().unwrap_or(1)
}

/// The prelude's `MAP_<ID>` constants (`lineart_xdog` → `MAP_LINEART_XDOG`), retired
/// maps included: they read absent. `MAP_SHOW_SLOTS` is a bit per show-filled slot
/// (`"source": "show"`), which `conditioning` swaps for `growth_wall` when the show
/// lacks it, so an effect saved with one of fey's curated orders still grows elsewhere.
pub fn map_constants_wgsl() -> String {
    let show_slots = catalog()
        .iter()
        .filter(|m| m.source.as_deref() == Some("show") && m.index < 32)
        .fold(0u32, |bits, m| bits | (1 << m.index));
    catalog()
        .iter()
        .map(|m| format!("const MAP_{}: u32 = {}u;\n", m.id.to_uppercase(), m.index))
        .chain(std::iter::once(format!("const MAP_SHOW_SLOTS: u32 = {show_slots}u;\n")))
        .collect()
}

// ── CPU bakes ────────────────────────────────────────────────────────────────

/// A file and what says it's still the one on disk.
type Stamp = (PathBuf, Option<SystemTime>);

fn stamp(path: &Path) -> Stamp {
    (path.to_path_buf(), std::fs::metadata(path).and_then(|m| m.modified()).ok())
}

/// What the wall bundle is made from (the pack's photos, depth + relief maps and masks).
#[derive(Debug, Clone)]
pub struct BundleInputs {
    lit: Option<PathBuf>,
    dark: Option<PathBuf>,
    depth: Option<PathBuf>,
    relief: Option<PathBuf>,
    masks: Vec<PathBuf>,
    width: u32,
    height: u32,
    coverage: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BundleKey(Vec<Option<Stamp>>, (u32, u32));

impl BundleInputs {
    pub fn from_pack(pack: &LoadedPack) -> Self {
        let file = |rel: Option<&String>| rel.map(|r| pack.pack_dir.join(r)).filter(|p| p.is_file());
        let m = &pack.manifest;
        let lit = file(m.surface_lit.as_ref()).or_else(|| file(m.surface.as_ref()));
        // The dark photo exists only beside a lit crop: a pack with one photo has no other.
        let dark = file(m.surface_lit.as_ref()).and_then(|_| file(m.surface.as_ref()));
        let beside = |name: &str| Some(pack.pack_dir.join(name)).filter(|p| p.is_file());
        Self {
            lit,
            dark,
            depth: beside(DEPTH_FILE),
            relief: beside(RELIEF_FILE),
            masks: pack.mask_paths(),
            width: pack.atlas_width,
            height: pack.atlas_height,
            coverage: pack.coverage.clone(),
        }
    }

    pub fn key(&self) -> BundleKey {
        let files = [&self.lit, &self.dark, &self.depth, &self.relief].map(|p| p.as_deref().map(stamp));
        BundleKey(files.into_iter().collect(), (self.width, self.height))
    }
}

/// One texture's worth of layers: each layer's whole mip chain, tightly packed,
/// level 0 first.
pub struct Layers {
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub bytes_per_texel: u32,
    pub layers: Vec<(u32, Vec<u8>)>,
}

pub struct BundleBaked {
    key: BundleKey,
    pub layers: Layers,
    pub flags: BundleFlags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BundleFlags {
    pub loaded: bool,
    pub dark: bool,
    pub depth: bool,
    pub relief: bool,
    /// The lit crop's linear luminance under the regions (`gpu::wall_luma`).
    pub wall_luma: f32,
}

fn srgb_to_linear(c: u8) -> f32 {
    static LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        })
    });
    LUT[c as usize]
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn open_rgba(path: &Path, w: u32, h: u32) -> Result<image::RgbaImage> {
    let img = image::open(path).with_context(|| format!("opening {}", path.display()))?.into_rgba8();
    Ok(if img.dimensions() == (w, h) {
        img
    } else {
        image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle)
    })
}

/// A 16-bit grey map (depth, relief) at the canvas size, as 0..1.
fn open_grey16(path: &Path, w: u32, h: u32) -> Result<Vec<f32>> {
    let g = image::open(path).with_context(|| format!("opening {}", path.display()))?.into_luma16();
    let g = if g.dimensions() == (w, h) {
        g
    } else {
        image::imageops::resize(&g, w, h, image::imageops::FilterType::Triangle)
    };
    Ok(g.into_raw().into_iter().map(|v| v as f32 / 65535.0).collect())
}

fn open_grey(path: &Path, w: u32, h: u32) -> Result<Vec<u8>> {
    let img = image::open(path).with_context(|| format!("opening {}", path.display()))?.into_luma8();
    Ok(if img.dimensions() == (w, h) {
        img.into_raw()
    } else {
        image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle).into_raw()
    })
}

/// Mip level count of a full chain.
pub fn mip_count(w: u32, h: u32) -> u32 {
    32 - w.max(h).max(1).leading_zeros()
}

fn mip_size(w: u32, h: u32, level: u32) -> (u32, u32) {
    ((w >> level).max(1), (h >> level).max(1))
}

/// Halve with the binomial `[1 3 3 1] / 8` kernel (not a box: a box's blocks show
/// through a B-spline read), edges clamped.
fn downsample(src: &[[f32; 4]], w: usize, h: usize) -> (Vec<[f32; 4]>, usize, usize) {
    const K: [f32; 4] = [0.125, 0.375, 0.375, 0.125];
    let (ow, oh) = ((w / 2).max(1), (h / 2).max(1));
    let clampi = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    let mut tmp = vec![[0.0f32; 4]; ow * h];
    for y in 0..h {
        for x in 0..ow {
            let mut acc = [0.0f32; 4];
            for (k, wk) in K.iter().enumerate() {
                let sx = clampi(2 * x as isize - 1 + k as isize, w);
                let p = src[y * w + sx];
                for c in 0..4 {
                    acc[c] += wk * p[c];
                }
            }
            tmp[y * ow + x] = acc;
        }
    }
    let mut out = vec![[0.0f32; 4]; ow * oh];
    for y in 0..oh {
        for x in 0..ow {
            let mut acc = [0.0f32; 4];
            for (k, wk) in K.iter().enumerate() {
                let sy = clampi(2 * y as isize - 1 + k as isize, h);
                let p = tmp[sy * ow + x];
                for c in 0..4 {
                    acc[c] += wk * p[c];
                }
            }
            out[y * ow + x] = acc;
        }
    }
    (out, ow, oh)
}

/// `base` and its whole mip chain, packed by `texel`.
fn mip_bytes(base: Vec<[f32; 4]>, w: u32, h: u32, texel: &dyn Fn(&[f32; 4], &mut Vec<u8>)) -> Vec<u8> {
    let mut out = Vec::new();
    let (mut level, mut lw, mut lh) = (base, w as usize, h as usize);
    for i in 0..mip_count(w, h) {
        for t in &level {
            texel(t, &mut out);
        }
        if i + 1 < mip_count(w, h) {
            let (next, nw, nh) = downsample(&level, lw, lh);
            (level, lw, lh) = (next, nw, nh);
        }
    }
    out
}

fn f16_texel(t: &[f32; 4], out: &mut Vec<u8>) {
    for v in t {
        out.extend_from_slice(&half::f16::from_f32(*v).to_bits().to_le_bytes());
    }
}

fn u8_texel(t: &[f32; 4], out: &mut Vec<u8>) {
    for v in t {
        out.push((v * 255.0).round().clamp(0.0, 255.0) as u8);
    }
}

/// Decode and bake the wall bundle (S1).
pub fn bake_bundle(inputs: &BundleInputs) -> Result<BundleBaked> {
    let (w, h) = (inputs.width, inputs.height);
    let n = (w * h) as usize;
    let key = inputs.key();
    // Without a photo the photo layers read 0, and depth still loads.
    let lit8 = match &inputs.lit {
        Some(p) => Some(open_rgba(p, w, h)?),
        None => None,
    };
    let lit: Vec<[f32; 3]> = match &lit8 {
        Some(img) => img.pixels().map(|p| [0, 1, 2].map(|c| srgb_to_linear(p[c]))).collect(),
        None => vec![[0.0; 3]; n],
    };
    let mean = |v: &[[f32; 3]]| (v.iter().map(|c| luma(*c) as f64).sum::<f64>() / n.max(1) as f64) as f32;
    let dark = match inputs.dark.as_ref().filter(|_| lit8.is_some()) {
        Some(p) => match open_rgba(p, w, h) {
            Ok(img) => {
                let d: Vec<[f32; 3]> = img.pixels().map(|p| [0, 1, 2].map(|c| srgb_to_linear(p[c]))).collect();
                // As the old `sample_image_alt`: raised to the lit crop's mean brightness.
                let level = (mean(&lit) / mean(&d).max(1e-4)).clamp(0.25, 32.0);
                Some(d.into_iter().map(|c| c.map(|v| v * level)).collect::<Vec<_>>())
            }
            Err(e) => {
                log::warn!("surface reads: dark photo not loaded: {e:#}");
                None
            }
        },
        None => None,
    };
    // A map that fails to open reads absent (0, its flag off); the rest still bakes.
    let grey16 = |path: &Option<PathBuf>| {
        let p = path.as_ref()?;
        open_grey16(p, w, h).inspect_err(|e| log::warn!("surface reads: {e:#}")).ok()
    };
    let depth = grey16(&inputs.depth);
    // Signed: 32768 is flat wall.
    let relief: Option<Vec<f32>> = grey16(&inputs.relief).map(|r| r.into_iter().map(|v| v * 2.0 - 1.0).collect());
    // The region union, the photo layers' blur weight.
    let mut union = vec![0u8; n];
    for path in &inputs.masks {
        match open_grey(path, w, h) {
            Ok(m) => union.iter_mut().zip(m).for_each(|(u, v)| *u = (*u).max(v)),
            Err(e) => log::warn!("surface reads: {e:#}"),
        }
    }
    let weight: Vec<f32> = union.iter().map(|&u| 0.02 + 0.98 * u as f32 / 255.0).collect();
    let weighted = |v: &[[f32; 3]]| -> Vec<[f32; 4]> {
        v.iter().zip(&weight).map(|(c, &wt)| [c[0] * wt, c[1] * wt, c[2] * wt, wt]).collect()
    };
    // Structure tensor of log luma (exposure-invariant), central differences.
    let log_l: Vec<f32> = lit.iter().map(|c| (luma(*c) + 1e-3).ln()).collect();
    let (wu, hu) = (w as usize, h as usize);
    let mut geo = vec![[0.0f32; 4]; n];
    for y in 0..hu {
        for x in 0..wu {
            let at = |xx: usize, yy: usize| log_l[yy * wu + xx];
            let gx = (at((x + 1).min(wu - 1), y) - at(x.saturating_sub(1), y)) * 0.5;
            let gy = (at(x, (y + 1).min(hu - 1)) - at(x, y.saturating_sub(1))) * 0.5;
            let i = y * wu + x;
            geo[i] = [
                depth.as_ref().map_or(0.0, |d| d[i]),
                gx * gx - gy * gy,
                2.0 * gx * gy,
                gx * gx + gy * gy,
            ];
        }
    }
    let flags = BundleFlags {
        loaded: lit8.is_some(),
        dark: dark.is_some(),
        depth: depth.is_some(),
        relief: relief.is_some(),
        wall_luma: lit8.as_ref().map_or(crate::wall_model::DEFAULT_WALL_LUMA, |img| crate::gpu::wall_luma(img.as_raw(), w, h, &inputs.coverage)),
    };
    let mut layers = vec![
        (0, mip_bytes(weighted(&lit), w, h, &f16_texel)),
        (1, mip_bytes(weighted(dark.as_deref().unwrap_or(&lit)), w, h, &f16_texel)),
        (2, mip_bytes(geo, w, h, &f16_texel)),
    ];
    // Without a relief map layer 3 stays as created: zeros.
    if let Some(r) = relief {
        layers.push((3, mip_bytes(r.into_iter().map(|v| [v, 0.0, 0.0, 0.0]).collect(), w, h, &f16_texel)));
    }
    Ok(BundleBaked {
        key,
        layers: Layers { width: w, height: h, mips: mip_count(w, h), bytes_per_texel: 8, layers },
        flags,
    })
}

/// What the conditioning set is read from.
#[derive(Debug, Clone, PartialEq)]
pub struct CondKey {
    index: Stamp,
    len: Option<u64>,
    pack_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct CondInputs {
    show_dir: PathBuf,
    pack_dir: PathBuf,
    width: u32,
    height: u32,
}

impl CondInputs {
    pub fn new(show_dir: &Path, pack: &LoadedPack) -> Self {
        Self {
            show_dir: show_dir.to_path_buf(),
            pack_dir: pack.pack_dir.clone(),
            width: pack.atlas_width,
            height: pack.atlas_height,
        }
    }

    fn index_path(&self) -> PathBuf {
        self.show_dir.join(FOLDER).join(INDEX_FILE)
    }

    pub fn key(&self) -> CondKey {
        let index = self.index_path();
        CondKey {
            len: std::fs::metadata(&index).ok().map(|m| m.len()),
            index: stamp(&index),
            pack_dir: self.pack_dir.clone(),
        }
    }
}

pub struct CondBaked {
    key: CondKey,
    /// `None`: no maps (no index, or one naming another pack).
    pub layers: Option<Layers>,
    pub bits: u32,
}

#[derive(Deserialize)]
struct MapsIndex {
    pack: String,
    maps: Vec<String>,
}

/// The ids `maps.json` lists, when it names the pack the engine plays.
fn read_index(inputs: &CondInputs) -> Result<Option<Vec<String>>> {
    let path = inputs.index_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let index: MapsIndex = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let same = |a: &Path, b: &Path| match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    if !same(&inputs.show_dir.join(&index.pack), &inputs.pack_dir) {
        log::warn!(
            "{} names pack {:?}, not the one playing ({}): every conditioning map reads absent until the hub remakes the set",
            path.display(),
            index.pack,
            inputs.pack_dir.display()
        );
        return Ok(None);
    }
    Ok(Some(index.maps))
}

/// Decode the set `maps.json` lists (S2). A map that fails to open is absent.
pub fn bake_conditioning(inputs: &CondInputs) -> CondBaked {
    let key = inputs.key();
    let ids = match read_index(inputs) {
        Ok(Some(ids)) => ids,
        Ok(None) => return CondBaked { key, layers: None, bits: 0 },
        Err(e) => {
            log::warn!("conditioning maps: {e:#}");
            return CondBaked { key, layers: None, bits: 0 };
        }
    };
    let (w, h) = (inputs.width, inputs.height);
    let dir = inputs.show_dir.join(FOLDER);
    let mut layers = Vec::new();
    let mut bits = 0u32;
    for id in ids {
        let Some(entry) = catalog().iter().find(|m| m.id == id && !m.retired) else {
            log::warn!("conditioning map {id:?} is not in the catalog (library/conditioning_maps.json): skipped");
            continue;
        };
        match open_rgba(&dir.join(format!("{id}.png")), w, h) {
            Ok(img) => {
                let base = img.pixels().map(|p| [0, 1, 2, 3].map(|c| p[c] as f32 / 255.0)).collect();
                layers.push((entry.index, mip_bytes(base, w, h, &u8_texel)));
                if entry.index < 32 {
                    bits |= 1 << entry.index;
                }
            }
            Err(e) => log::warn!("conditioning map {id}: {e:#}"),
        }
    }
    log::info!("conditioning maps: {} loaded from {}", layers.len(), dir.display());
    CondBaked {
        key,
        layers: Some(Layers { width: w, height: h, mips: mip_count(w, h), bytes_per_texel: 4, layers }),
        bits,
    }
}

/// The SDF atlas's slice size: half the canvas, rounded up.
pub fn sdf_size(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(2).max(1), h.div_ceil(2).max(1))
}

pub struct SdfBaked {
    pub shape: Vec<u32>,
    /// `R16Float` at [`sdf_size`].
    pub data: Vec<u8>,
    pub inv_deepest: f32,
}

/// Signed distance (canvas heights, + inside) to the edge of the union of `shape`'s
/// raw masks, at half resolution (S4). A merged shape closes hairline seams first,
/// so the joins between members are not edges.
pub fn bake_sdf(shape: &[u32], masks: &mut dyn FnMut(u32) -> Result<Vec<u8>>, w: u32, h: u32) -> Result<SdfBaked> {
    let (wu, hu) = (w as usize, h as usize);
    let mut union = vec![0u8; wu * hu];
    for &s in shape {
        for (u, v) in union.iter_mut().zip(masks(s)?) {
            *u = u.saturating_add(v);
        }
    }
    let mut inside: Vec<bool> = union.iter().map(|&v| v >= 128).collect();
    if shape.len() > 1 {
        // The joins between members are not edges (like the edge fade's).
        inside = crate::feather::closed_depth(&inside, wu, hu).iter().map(|&d| d > 0.0).collect();
    }
    let outside: Vec<bool> = inside.iter().map(|&v| !v).collect();
    let cap = (wu.max(hu)) as f32;
    let d_in = crate::feather::distance_to_false(&inside, wu, hu);
    let d_out = crate::feather::distance_to_false(&outside, wu, hu);
    let full: Vec<f32> = (0..wu * hu)
        .map(|i| if inside[i] { d_in[i].min(cap) - 0.5 } else { 0.5 - d_out[i].min(cap) })
        .collect();
    let (sw, sh) = sdf_size(w, h);
    let mut data = Vec::with_capacity((sw * sh * 2) as usize);
    let mut deepest = 0.0f32;
    for y in 0..sh as usize {
        for x in 0..sw as usize {
            let mut acc = 0.0;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (fx, fy) = ((2 * x + dx).min(wu - 1), (2 * y + dy).min(hu - 1));
                acc += full[fy * wu + fx];
            }
            let v = acc * 0.25 / h as f32;
            deepest = deepest.max(v);
            data.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
        }
    }
    Ok(SdfBaked { shape: shape.to_vec(), data, inv_deepest: 1.0 / deepest.max(1e-4) })
}

fn bake_sdfs(shapes: &[Vec<u32>], paths: &[PathBuf], w: u32, h: u32) -> Vec<Result<SdfBaked>> {
    let mut cache: HashMap<u32, Vec<u8>> = HashMap::new();
    let mut read = |s: u32| -> Result<Vec<u8>> {
        if let Some(m) = cache.get(&s) {
            return Ok(m.clone());
        }
        let path = paths.get(s as usize).with_context(|| format!("no mask for slice {s}"))?;
        let m = open_grey(path, w, h)?;
        cache.insert(s, m.clone());
        Ok(m)
    };
    shapes.iter().map(|shape| bake_sdf(shape, &mut read, w, h)).collect()
}

// ── GPU side ─────────────────────────────────────────────────────────────────

/// What `FrameState` tells shaders about the surface.
#[derive(Debug, Clone, Copy, Default)]
pub struct SurfaceFlags {
    pub bundle: BundleFlags,
    pub conditioning_bits: u32,
}

struct Tex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Tex {
    fn new(device: &wgpu::Device, label: &str, format: wgpu::TextureFormat, size: (u32, u32, u32), mips: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: size.2 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Self { texture, view }
    }

    /// A 1×1 zero stand-in with `layers` layers (zeroed by wgpu on creation).
    fn dummy(device: &wgpu::Device, label: &str, format: wgpu::TextureFormat, layers: u32) -> Self {
        Self::new(device, label, format, (1, 1, layers), 1)
    }

    fn bytes(&self) -> u64 {
        let s = self.texture.size();
        let texel = self.texture.format().block_copy_size(None).unwrap_or(4) as u64;
        let mut total = 0;
        for m in 0..self.texture.mip_level_count() {
            let (w, h) = mip_size(s.width, s.height, m);
            total += w as u64 * h as u64 * texel;
        }
        total * s.depth_or_array_layers as u64
    }
}

fn write_layer(queue: &wgpu::Queue, tex: &Tex, layers: &Layers, layer: u32, bytes: &[u8]) {
    let mut offset = 0usize;
    for m in 0..layers.mips {
        let (w, h) = mip_size(layers.width, layers.height, m);
        let len = (w * h * layers.bytes_per_texel) as usize;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex.texture,
                mip_level: m,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            &bytes[offset..offset + len],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * layers.bytes_per_texel),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        offset += len;
    }
}

/// `job` on a thread of its own; its one result arrives on the receiver.
fn spawn_job<T: Send + 'static>(name: &str, job: impl FnOnce() -> T + Send + 'static) -> Receiver<T> {
    let (tx, rx) = crossbeam_channel::bounded(1);
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let _ = tx.send(job());
        })
        .expect("spawning a thread");
    rx
}

/// A job's result once it has one; the slot empties when it does, or when the
/// worker died without one.
fn take_done<T>(job: &mut Option<Receiver<T>>) -> Option<T> {
    let result = job.as_ref()?.try_recv();
    match result {
        Ok(v) => {
            *job = None;
            Some(v)
        }
        Err(crossbeam_channel::TryRecvError::Disconnected) => {
            *job = None;
            None
        }
        Err(crossbeam_channel::TryRecvError::Empty) => None,
    }
}

/// A finished job, uploading into a fresh texture one layer per frame; it swaps in
/// whole, so a plan never reads a half-landed set.
enum Landing {
    Bundle { tex: Tex, baked: BundleBaked, next: usize },
    Cond { tex: Option<Tex>, baked: CondBaked, next: usize },
    Sdf(SdfBaked),
}

pub struct SurfaceGpu {
    /// Off: every load happens inline (tests that build plans by hand). `Core`
    /// turns it on: loads run on workers and land through [`Self::poll`].
    pub async_loads: bool,
    bundle: Tex,
    conditioning: Tex,
    sdf: Tex,
    flags: SurfaceFlags,
    bundle_key: Option<BundleKey>,
    bundle_job: Option<Receiver<Result<BundleBaked>>>,
    cond_key: Option<CondKey>,
    cond_job: Option<Receiver<CondBaked>>,
    /// Shape (sorted region slices) → (atlas slice, 1 / deepest inside distance).
    sdf_slots: HashMap<Vec<u32>, (u32, f32)>,
    sdf_wanted: HashSet<Vec<u32>>,
    sdf_queue: Vec<Vec<u32>>,
    sdf_job: Option<Receiver<Vec<Result<SdfBaked>>>>,
    sdf_masks: Vec<PathBuf>,
    /// The pack the held shapes were measured on (one per engine; tests swap).
    sdf_pack: PathBuf,
    canvas: (u32, u32),
    landing: VecDeque<Landing>,
    /// Bundles and conditioning sets landed so far: the surface half of a bake's key
    /// (shader-memory P3, `GpuContext::bake_surface_version`). Region distance isn't in
    /// it: a new shape changes no other shape's slice.
    version: u64,
}

/// Slices the SDF atlas may grow to (`Limits::default().max_texture_array_layers`).
const SDF_MAX_SLICES: u32 = 256;

impl SurfaceGpu {
    pub fn new(device: &wgpu::Device, pack: &LoadedPack) -> Self {
        Self {
            async_loads: false,
            bundle: Tex::dummy(device, "surface bundle (none yet)", BUNDLE_FORMAT, BUNDLE_LAYERS),
            conditioning: Tex::dummy(device, "conditioning maps (none)", CONDITIONING_FORMAT, catalog_layers()),
            sdf: Tex::dummy(device, "region sdf atlas (empty)", SDF_FORMAT, 1),
            flags: SurfaceFlags::default(),
            bundle_key: None,
            bundle_job: None,
            cond_key: None,
            cond_job: None,
            sdf_slots: HashMap::new(),
            sdf_wanted: HashSet::new(),
            sdf_queue: Vec::new(),
            sdf_job: None,
            sdf_masks: pack.mask_paths(),
            sdf_pack: pack.pack_dir.clone(),
            canvas: (pack.atlas_width, pack.atlas_height),
            landing: VecDeque::new(),
            version: 0,
        }
    }

    /// Moves each time a bundle or a conditioning set lands.
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn bundle_view(&self) -> &wgpu::TextureView {
        &self.bundle.view
    }
    pub fn conditioning_view(&self) -> &wgpu::TextureView {
        &self.conditioning.view
    }
    pub fn sdf_view(&self) -> &wgpu::TextureView {
        &self.sdf.view
    }
    pub fn flags(&self) -> SurfaceFlags {
        self.flags
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.bundle.bytes() + self.conditioning.bytes() + self.sdf.bytes()
    }

    /// Nothing baking or waiting to land.
    pub fn settled(&self) -> bool {
        self.bundle_job.is_none()
            && self.cond_job.is_none()
            && self.sdf_job.is_none()
            && self.sdf_queue.is_empty()
            && self.landing.is_empty()
    }

    /// Make the bundle follow the pack's photos + depth and relief maps: re-baked when one of
    /// them changed on disk (checked at every plan build and when `maps.json` moves:
    /// the hub rewrites the index right after a depth map lands).
    pub fn ensure_bundle(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, pack: &LoadedPack) {
        let inputs = BundleInputs::from_pack(pack);
        let key = inputs.key();
        if self.bundle_key.as_ref() == Some(&key) {
            return;
        }
        self.bundle_key = Some(key);
        if self.async_loads {
            // A newer job replaces an older one: its result is dropped.
            self.bundle_job = Some(spawn_job("surface-bake", move || bake_bundle(&inputs)));
        } else {
            self.accept_bundle(device, bake_bundle(&inputs));
            self.land_all(device, queue);
        }
    }

    fn accept_bundle(&mut self, device: &wgpu::Device, baked: Result<BundleBaked>) {
        match baked {
            Ok(baked) if Some(&baked.key) == self.bundle_key.as_ref() => {
                let l = &baked.layers;
                let tex = Tex::new(device, "surface bundle", BUNDLE_FORMAT, (l.width, l.height, BUNDLE_LAYERS), l.mips);
                self.landing.retain(|x| !matches!(x, Landing::Bundle { .. }));
                self.landing.push_back(Landing::Bundle { tex, baked, next: 0 });
            }
            Ok(_) => {} // superseded
            Err(e) => {
                log::warn!("surface reads: the wall bundle failed to bake, shaders keep the last one: {e:#}");
                // A photo caught mid-write: forget the key so the next plan build or
                // index change bakes again instead of waiting for another file change.
                self.bundle_key = None;
            }
        }
    }

    /// Make the conditioning set follow `<show>/conditioning/maps.json`.
    pub fn ensure_conditioning(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, show_dir: &Path, pack: &LoadedPack) {
        let inputs = CondInputs::new(show_dir, pack);
        let key = inputs.key();
        if self.cond_key.as_ref() == Some(&key) {
            return;
        }
        self.cond_key = Some(key);
        if self.async_loads {
            self.cond_job = Some(spawn_job("conditioning-load", move || bake_conditioning(&inputs)));
        } else {
            self.accept_conditioning(device, bake_conditioning(&inputs));
            self.land_all(device, queue);
        }
    }

    fn accept_conditioning(&mut self, device: &wgpu::Device, baked: CondBaked) {
        if Some(&baked.key) != self.cond_key.as_ref() {
            return;
        }
        let tex = baked.layers.as_ref().map(|l| {
            Tex::new(device, "conditioning maps", CONDITIONING_FORMAT, (l.width, l.height, catalog_layers()), l.mips)
        });
        self.landing.retain(|x| !matches!(x, Landing::Cond { .. }));
        self.landing.push_back(Landing::Cond { tex, baked, next: 0 });
    }

    /// Bake region distance for every shape not held or coming yet.
    pub fn request_sdf(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pack: &LoadedPack,
        shapes: impl IntoIterator<Item = Vec<u32>>,
    ) {
        if pack.pack_dir != self.sdf_pack {
            // Another pack on the same context (tests): its shapes are other shapes.
            self.sdf_pack = pack.pack_dir.clone();
            self.sdf_masks = pack.mask_paths();
            self.canvas = (pack.atlas_width, pack.atlas_height);
            self.sdf_slots.clear();
            self.sdf_wanted.clear();
            self.sdf_queue.clear();
            // The old pack's shapes still baking or waiting to land would land under
            // keys the new pack's shapes share (`[0]`, …): drop them.
            self.sdf_job = None;
            self.landing.retain(|l| !matches!(l, Landing::Sdf(_)));
        }
        for shape in shapes {
            if !shape.is_empty() && self.sdf_wanted.insert(shape.clone()) {
                self.sdf_queue.push(shape);
            }
        }
        if !self.async_loads && !self.sdf_queue.is_empty() {
            let shapes = std::mem::take(&mut self.sdf_queue);
            let (w, h) = self.canvas;
            let done = bake_sdfs(&shapes, &self.sdf_masks, w, h);
            self.land_sdfs(done);
            self.land_all(device, queue);
        }
    }

    /// Queue finished region-distance bakes to land.
    fn land_sdfs(&mut self, done: Vec<Result<SdfBaked>>) {
        for baked in done {
            match baked {
                Ok(b) => self.landing.push_back(Landing::Sdf(b)),
                Err(e) => log::warn!("region distance: {e:#}"),
            }
        }
    }

    /// The shape's `LayerParams.sdf`: (slice, 1 / deepest, landed, 0).
    pub fn sdf_params(&self, shape: &[u32]) -> [f32; 4] {
        match self.sdf_slots.get(shape) {
            Some(&(slice, inv)) => [slice as f32, inv, 1.0, 0.0],
            None => [0.0; 4],
        }
    }

    /// Between frames: collect finished jobs, start queued ones, land one layer.
    /// True when a texture was swapped or grew: the plans must re-point their bind
    /// groups (`PassPlan::surface_landed`).
    pub fn poll(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if let Some(baked) = take_done(&mut self.bundle_job) {
            self.accept_bundle(device, baked);
        }
        if let Some(baked) = take_done(&mut self.cond_job) {
            self.accept_conditioning(device, baked);
        }
        if let Some(done) = take_done(&mut self.sdf_job) {
            self.land_sdfs(done);
        }
        if self.sdf_job.is_none() && !self.sdf_queue.is_empty() {
            let shapes = std::mem::take(&mut self.sdf_queue);
            let masks = self.sdf_masks.clone();
            let (w, h) = self.canvas;
            self.sdf_job = Some(spawn_job("region-sdf-bake", move || bake_sdfs(&shapes, &masks, w, h)));
        }
        self.land_one(device, queue)
    }

    /// Block until every requested load has landed (`render-core --still`: a
    /// still shows the wall the scene reads, not one mid-load).
    pub fn finish(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let mut rebind = false;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !self.settled() && std::time::Instant::now() < deadline {
            rebind |= self.poll(device, queue);
            if self.landing.is_empty() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        rebind
    }

    fn land_all(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        while !self.landing.is_empty() {
            self.land_one(device, queue);
        }
    }

    /// Upload one layer of the front landing. True when a texture swapped or grew.
    fn land_one(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let Some(front) = self.landing.front_mut() else { return false };
        match front {
            Landing::Bundle { tex, baked, next } => {
                let (layer, bytes) = &baked.layers.layers[*next];
                write_layer(queue, tex, &baked.layers, *layer, bytes);
                *next += 1;
                if *next < baked.layers.layers.len() {
                    return false;
                }
                let Some(Landing::Bundle { tex, baked, .. }) = self.landing.pop_front() else { unreachable!() };
                self.bundle = tex;
                self.flags.bundle = baked.flags;
                self.version += 1;
                log::info!(
                    "surface bundle landed ({}×{}, dark photo {}, depth {}, relief {})",
                    baked.layers.width,
                    baked.layers.height,
                    baked.flags.dark,
                    baked.flags.depth,
                    baked.flags.relief
                );
                true
            }
            Landing::Cond { tex, baked, next } => {
                if let (Some(t), Some(layers)) = (tex.as_ref(), baked.layers.as_ref()) {
                    if let Some((layer, bytes)) = layers.layers.get(*next) {
                        write_layer(queue, t, layers, *layer, bytes);
                        *next += 1;
                        if *next < layers.layers.len() {
                            return false;
                        }
                    }
                }
                let Some(Landing::Cond { tex, baked, .. }) = self.landing.pop_front() else { unreachable!() };
                self.conditioning = tex.unwrap_or_else(|| {
                    Tex::dummy(device, "conditioning maps (none)", CONDITIONING_FORMAT, catalog_layers())
                });
                self.flags.conditioning_bits = baked.bits;
                self.version += 1;
                true
            }
            Landing::Sdf(_) => {
                let Some(Landing::Sdf(baked)) = self.landing.pop_front() else { unreachable!() };
                self.land_sdf(device, queue, baked)
            }
        }
    }

    fn land_sdf(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, baked: SdfBaked) -> bool {
        let (sw, sh) = sdf_size(self.canvas.0, self.canvas.1);
        let used = self.sdf_slots.len() as u32;
        if used >= SDF_MAX_SLICES {
            log::warn!("region distance: {SDF_MAX_SLICES} shapes held, {:?} reads deep inside", baked.shape);
            return false;
        }
        let size = self.sdf.texture.size();
        let mut grew = false;
        if size.width != sw || used >= size.depth_or_array_layers {
            let layers = (used + 1).next_power_of_two().clamp(8, SDF_MAX_SLICES);
            let tex = Tex::new(device, "region sdf atlas", SDF_FORMAT, (sw, sh, layers), 1);
            if size.width == sw && used > 0 {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sdf atlas grow") });
                enc.copy_texture_to_texture(
                    self.sdf.texture.as_image_copy(),
                    tex.texture.as_image_copy(),
                    wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: used },
                );
                queue.submit([enc.finish()]);
            }
            self.sdf = tex;
            grew = true;
        }
        let layers = Layers { width: sw, height: sh, mips: 1, bytes_per_texel: 2, layers: Vec::new() };
        write_layer(queue, &self.sdf, &layers, used, &baked.data);
        self.sdf_slots.insert(baked.shape, (used, baked.inv_deepest));
        grew
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// sRGB byte → linear, as the bake decodes photos.
    pub(crate) fn srgb(v: u8) -> f32 {
        srgb_to_linear(v)
    }

    #[test]
    fn the_catalog_is_contiguous_and_makes_constants() {
        let mut seen: Vec<u32> = catalog().iter().map(|m| m.index).collect();
        seen.sort();
        assert_eq!(seen, (0..catalog().len() as u32).collect::<Vec<_>>(), "indices unique and 0..n-1");
        let consts = map_constants_wgsl();
        assert!(consts.contains("const MAP_LINEART_XDOG: u32 = 2u;"), "{consts}");
        assert!(consts.contains("const MAP_SURFACE_MASK: u32"));
        assert!(consts.contains("const MAP_DEPTH_NORMALS: u32"));
        // growth_show_1..8 are slots 15..22: the prelude's fallback to growth_wall keys on these bits.
        assert!(consts.contains(&format!("const MAP_SHOW_SLOTS: u32 = {}u;", 0xFFu32 << 15)), "{consts}");
    }

    #[test]
    fn mips_keep_the_mean() {
        let (w, h) = (37u32, 20u32);
        let base: Vec<[f32; 4]> = (0..w * h).map(|i| [(i % 7) as f32, (i % 3) as f32, 1.0, (i % 5) as f32 * 0.1]).collect();
        let mean = |v: &[[f32; 4]]| v.iter().map(|t| t[0] as f64).sum::<f64>() / v.len() as f64;
        let m0 = mean(&base);
        let (m1, ..) = downsample(&base, w as usize, h as usize);
        assert!((mean(&m1) - m0).abs() < 0.08 * m0, "{} vs {}", mean(&m1), m0);
        let bytes = mip_bytes(base, w, h, &f16_texel);
        let texels: u32 = (0..mip_count(w, h)).map(|m| mip_size(w, h, m)).map(|(a, b)| a * b).sum();
        assert_eq!(bytes.len() as u32, texels * 8);
    }

    #[test]
    fn sdf_is_zero_on_the_edge_and_a_merge_has_no_seam() {
        let (w, h) = (64u32, 32u32);
        let rect = |x0: usize, x1: usize| -> Vec<u8> {
            (0..(w * h) as usize).map(|i| if (x0..x1).contains(&(i % 64)) && (8..24).contains(&(i / 64)) { 255 } else { 0 }).collect()
        };
        let masks = [rect(8, 32), rect(32, 56)];
        let mut read = |s: u32| Ok(masks[s as usize].clone());
        let one = bake_sdf(&[0], &mut read, w, h).unwrap();
        let (sw, _) = sdf_size(w, h);
        let at = |b: &SdfBaked, x: usize, y: usize| {
            half::f16::from_bits(u16::from_le_bytes([b.data[(y * sw as usize + x) * 2], b.data[(y * sw as usize + x) * 2 + 1]])).to_f32()
        };
        // Half-res texel 16 covers canvas px 32-33: just outside region 0's right edge (x = 32).
        // Canvas px 32 centre is 0.5 px outside, 33 is 1.5: their mean is −1 px.
        let px = 1.0 / h as f32;
        assert!((at(&one, 16, 8) + px).abs() < 0.2 * px, "{}", at(&one, 16, 8) / px);
        assert!(at(&one, 10, 8) > 0.0 && at(&one, 20, 8) < 0.0);
        let merged = bake_sdf(&[0, 1], &mut read, w, h).unwrap();
        assert!(at(&merged, 16, 8) > 3.0 * px, "no edge on the seam: {}", at(&merged, 16, 8) / px);
        assert!((1.0 / merged.inv_deepest - 8.0 * px).abs() < 1.5 * px, "deepest ≈ 8 px: {}", 1.0 / merged.inv_deepest / px);
    }
}
