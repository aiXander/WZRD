"""
Pack authoring — the offline → runtime data contract.

Takes a set of semantic mask PNGs (typically the output of
:func:`wzrd.islands.extract_color_regions`, possibly hand-edited / SAM-refined)
and a small hand-authored tags file, and emits a self-contained directory
that the realtime render-core consumes:

    <pack>/
      pack.json             # pack schema, version 1
      surface.png           # darkened / aligned surface (for preview overlay)
      masks/
        000_<id>.png        # antialiased grayscale, projector-resolution
        001_<id>.png
        ...
      references/
        photo.jpg           # original capture (optional)
        canny.png           # optional alignment aid

Identity is *semantic*: every region has a stable ``id`` (assigned by the
human / agent in ``tags.json``), and the runtime contract guarantees that
``id``, ``groups``, and ``parent`` survive re-shoots and
re-segmentations.  Mask filenames are an implementation detail (D7).

Tags file schema (all keys optional except per-mask ``id``):

    {
      "projector_resolution": [1920, 1080],
      "source_capture": "path/to/photo.jpg",
      "canny": "path/to/canny.png",
      "background": true,             // generate `000_background.png`
                                       // as the complement of all masks
      "regions": {                    // old spelling: "layers"
        "region_mask_001_color_000afe.webp": {
          "id": "trunk",
          "label": "trunk",
          "tags": ["tree", "structure"],
          "parent": null,
          "z": 1,
          "source_box": [x0, y0, x1, y1]   // in this mask file's pixels
        },
        ...
      },
      "groups": [
        {"id": "leaves", "members": ["leaf_a", "leaf_b"]}
      ]
    }

If a mask file isn't named in ``regions``, its ``id`` defaults to its stem
and it gets z-order = file order. A region's ``tags`` come out as ``groups`` in
``pack.json`` (tag ``x`` = membership of group ``x``, unioned with a group of
that id); regions themselves carry none.

``source_box`` (gig contract C4) is the region's padded box — the frame its
clips are rendered for and placed into. It comes from the tags entry, else
from an ``islands.json`` next to the masks (``extract_color_regions``
output). It goes through the same mapping as its mask (uncrop into the
surface frame, scale to projector resolution) and is written per region as
``[x0, y0, x1, y1]``, max-exclusive like ``bbox``. It may extend past the
canvas: the padding is real clip frame that simply falls off-surface.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from .utils import uncrop_array_to_size, uncrop_box

PathLike = Union[str, Path]

PACK_VERSION = 1
MAX_REGIONS = 256  # D4: Texture2DArray hard cap


# ──────────────────────────────────────────────────────────────────────────────
# Mask discovery
# ──────────────────────────────────────────────────────────────────────────────

_MASK_EXTS = {".png", ".webp", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def islands_source_boxes(masks_dir: Path) -> Dict[str, List[int]]:
    """``region_mask`` filename -> padded ``source_box`` as [x0, y0, x1, y1],
    from an ``islands.json`` in *masks_dir* (empty when there is none)."""
    meta_path = Path(masks_dir) / "islands.json"
    if not meta_path.is_file():
        return {}
    with open(meta_path) as f:
        meta = json.load(f)
    boxes: Dict[str, List[int]] = {}
    for region in meta.get("regions", []):
        box = region.get("source_box")
        if region.get("region_mask") and box:
            x, y = int(box["x"]), int(box["y"])
            boxes[region["region_mask"]] = [x, y, x + int(box["width"]), y + int(box["height"])]
    return boxes


def _map_box(
    box: List[float],
    mask_size: Tuple[int, int],
    frame: Optional[Tuple[int, int]],
    target: Tuple[int, int],
) -> List[int]:
    """A box in mask pixels -> projector pixels, via the exact mask mapping."""
    size = mask_size
    if frame is not None and mask_size != frame:
        box, size = uncrop_box(box, mask_size, frame), frame
    sx, sy = target[0] / size[0], target[1] / size[1]
    x0, y0, x1, y1 = box
    return [round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)]


def _discover_masks(masks_dir: Path) -> List[Path]:
    """Return mask files in deterministic order.

    If an ``islands.json`` sits in ``masks_dir`` (the wzrd.islands output
    convention), respect its ``regions`` ordering — that's the order the
    upstream segmenter chose.  Otherwise sort by filename.
    """
    islands_meta = masks_dir / "islands.json"
    if islands_meta.is_file():
        with open(islands_meta) as f:
            meta = json.load(f)
        ordered: List[Path] = []
        for region in meta.get("regions", []):
            name = region.get("region_mask")
            if not name:
                continue
            p = masks_dir / name
            if p.is_file():
                ordered.append(p)
        if ordered:
            return ordered

    return sorted(
        p for p in masks_dir.iterdir()
        if p.suffix.lower() in _MASK_EXTS
        and not p.name.startswith("quantized")
        and not p.name.startswith("region_crop_")  # secondary aid output
    )


# ──────────────────────────────────────────────────────────────────────────────
# Mask normalisation
# ──────────────────────────────────────────────────────────────────────────────

def _load_grayscale(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"could not read mask {path}")
    if img.ndim == 3:
        if img.shape[2] == 4:  # RGBA — use alpha if present and non-trivial
            alpha = img[..., 3]
            if alpha.min() != alpha.max():
                img = alpha
            else:
                img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _normalise_mask(
    mask: np.ndarray,
    target_w: int,
    target_h: int,
    feather_px: int = 0,
    surface_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Bring a mask to projector resolution, optionally feather edges.

    A mask at another size than the surface came from a model's re-render
    of it (a segmentation map at the model's native aspect), so it is first
    uncropped into the surface's frame — uniform scale, black bands, never a
    stretch (D8). Surface → projector resolution is then a plain resize, the
    same canvas → raster scale the engine applies.

    Result is uint8 grayscale.  The masks are *soft-edged* by design — the
    renderer wants antialiased boundaries to avoid pixel-grid seams between
    adjacent semantic regions.
    """
    if surface_size is not None and (mask.shape[1], mask.shape[0]) != surface_size:
        mask = uncrop_array_to_size(mask, surface_size)
    if mask.shape[:2] != (target_h, target_w):
        mask = cv2.resize(
            mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR
        )

    if feather_px > 0:
        ksize = max(3, feather_px * 2 + 1)
        mask = cv2.GaussianBlur(mask, (ksize, ksize), feather_px / 2.0)

    return mask.astype(np.uint8)


def _bbox_and_centroid(mask: np.ndarray) -> Tuple[List[int], List[float], int]:
    """Return ([x0,y0,x1,y1], [cx,cy], area_px) for a grayscale mask.

    Bbox is computed on a thresholded binary mask (>=128).  Centroid is the
    *weighted* centroid (pixel value as weight), which is more stable for soft
    masks than the binary centroid.
    """
    binary = mask >= 128
    area_px = int(binary.sum())
    if area_px == 0:
        h, w = mask.shape[:2]
        return [0, 0, w, h], [w / 2.0, h / 2.0], 0

    ys, xs = np.where(binary)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    weights = mask.astype(np.float64)
    total = weights.sum()
    yy, xx = np.indices(mask.shape, dtype=np.float64)
    cx = float((xx * weights).sum() / total)
    cy = float((yy * weights).sum() / total)
    return [x0, y0, x1, y1], [cx, cy], area_px


# ──────────────────────────────────────────────────────────────────────────────
# Tags / identity resolution
# ──────────────────────────────────────────────────────────────────────────────

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_\-]+")


def _sanitize_id(raw: str) -> str:
    """Coerce a string into a safe region id ([a-zA-Z0-9_-])."""
    cleaned = _SAFE_ID_RE.sub("_", raw).strip("_")
    return cleaned or "layer"  # old word kept: an id has to survive a rebuild


def _resolve_region_meta(
    mask_path: Path,
    z_default: int,
    tags_regions: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Look up per-mask metadata from the tags file, with sensible defaults.

    Lookup keys tried in order: full filename, stem, prefix-stripped stem.
    """
    candidates = [
        mask_path.name,
        mask_path.stem,
    ]
    # `region_mask_001_color_xxxxxx` → `001_color_xxxxxx`
    if mask_path.stem.startswith("region_mask_"):
        candidates.append(mask_path.stem[len("region_mask_"):])

    entry: Dict[str, Any] = {}
    for k in candidates:
        if k in tags_regions:
            entry = dict(tags_regions[k])
            break

    if "id" not in entry:
        entry["id"] = _sanitize_id(mask_path.stem)
    else:
        entry["id"] = _sanitize_id(str(entry["id"]))
    entry.setdefault("label", entry["id"])
    entry.setdefault("tags", [])
    entry.setdefault("parent", None)
    entry.setdefault("z", z_default)
    return entry


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def build_pack(
    masks_dir: PathLike,
    output_dir: PathLike,
    surface: Optional[PathLike] = None,
    tags: Optional[Union[PathLike, Dict[str, Any]]] = None,
    projector_resolution: Optional[Tuple[int, int]] = None,
    source_capture: Optional[PathLike] = None,
    canny: Optional[PathLike] = None,
    feather_px: int = 1,
    include_background: bool = False,
    mask_frame: Optional[Tuple[int, int]] = None,
    surface_lit: Optional[PathLike] = None,
    depth: Optional[PathLike] = None,
    relief: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Emit a pack from masks + surface + tags.

    Args:
        masks_dir: Directory containing mask images (raw, or a
            ``wzrd.islands.extract_color_regions`` output dir).
        output_dir: Destination — created if absent, files written into it.
        surface: Path to the darkened / aligned surface image (becomes
            ``surface.png`` in the pack).  Optional but recommended; if
            absent the projector_resolution must be set explicitly.
        tags: Path to a tags JSON file *or* an already-parsed dict.  See the
            module docstring for the schema.
        projector_resolution: Override (width, height).  Defaults to the
            surface image resolution, or the first mask's resolution if
            no surface is supplied.
        source_capture: Path to the original photo (copied into
            ``references/photo<ext>`` for preview overlays).
        canny: Path to a canny/edge reference (copied into ``references/``).
        feather_px: Gaussian-blur radius applied to each mask after resize.
            Set to 0 to keep hard edges.
        include_background: If true, generates ``000_background.png`` as the
            complement of the union of all input masks.
        mask_frame: (width, height) masks of another size are uncropped
            into before scaling to projector resolution. Defaults to the
            surface's size; pass the project canvas when there is no surface.
        depth: The surface's depth map (``wzrd.depth``, 16-bit grey at the canvas):
            copied as ``depth.png``, which the engine reads as ``sample_depth``
            by the file's presence (no manifest field: it may arrive after the
            pack, see ``attach_depth``).
        relief: The surface's relief map (``wzrd.depth_tune``), copied as
            ``relief.png`` beside it (only with *depth*).
        surface_lit: Path to the bright crop the surface was darkened from
            (becomes ``surface_lit.png``). Preview only: the operator's
            lit view of the wall, frame-for-frame with ``surface``.

    Returns:
        The serialised ``pack.json`` manifest content as a dict.
    """
    masks_dir = Path(masks_dir)
    output_dir = Path(output_dir)
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"masks_dir not found: {masks_dir}")

    if isinstance(tags, (str, Path)):
        with open(tags) as f:
            tags_data: Dict[str, Any] = json.load(f)
    elif isinstance(tags, dict):
        tags_data = tags
    else:
        tags_data = {}

    tags_regions: Dict[str, Dict[str, Any]] = tags_data.get("regions") or tags_data.get("layers") or {}
    tags_groups: List[Dict[str, Any]] = tags_data.get("groups", []) or []

    if projector_resolution is None:
        if "projector_resolution" in tags_data:
            projector_resolution = tuple(tags_data["projector_resolution"])  # type: ignore[assignment]
        elif surface is not None:
            surf_arr = cv2.imread(str(surface), cv2.IMREAD_UNCHANGED)
            if surf_arr is None:
                raise FileNotFoundError(f"could not read surface {surface}")
            projector_resolution = (surf_arr.shape[1], surf_arr.shape[0])
        else:
            # Last resort: use the first mask's dimensions
            mask_files = _discover_masks(masks_dir)
            if not mask_files:
                raise ValueError(f"no masks found in {masks_dir}")
            first = _load_grayscale(mask_files[0])
            projector_resolution = (first.shape[1], first.shape[0])
    pw, ph = int(projector_resolution[0]), int(projector_resolution[1])

    output_dir.mkdir(parents=True, exist_ok=True)
    masks_out = output_dir / "masks"
    masks_out.mkdir(exist_ok=True)
    refs_out = output_dir / "references"

    # Surface
    surface_rel: Optional[str] = None
    surface_size: Optional[Tuple[int, int]] = None
    if surface is not None:
        surf_arr = cv2.imread(str(surface), cv2.IMREAD_COLOR)
        if surf_arr is None:
            raise FileNotFoundError(f"could not read surface {surface}")
        surface_size = (surf_arr.shape[1], surf_arr.shape[0])
        if (surf_arr.shape[1], surf_arr.shape[0]) != (pw, ph):
            surf_arr = cv2.resize(surf_arr, (pw, ph), interpolation=cv2.INTER_AREA)
        surface_rel = "surface.png"
        cv2.imwrite(str(output_dir / surface_rel), surf_arr)

    surface_lit_rel: Optional[str] = None
    if surface_lit is not None:
        lit_arr = cv2.imread(str(surface_lit), cv2.IMREAD_COLOR)
        if lit_arr is None:
            raise FileNotFoundError(f"could not read surface_lit {surface_lit}")
        if (lit_arr.shape[1], lit_arr.shape[0]) != (pw, ph):
            lit_arr = cv2.resize(lit_arr, (pw, ph), interpolation=cv2.INTER_AREA)
        surface_lit_rel = "surface_lit.png"
        cv2.imwrite(str(output_dir / surface_lit_rel), lit_arr)

    if depth is not None:
        attach_depth(output_dir, depth, (pw, ph), relief)

    # Reference images
    ref_capture_rel: Optional[str] = None
    if source_capture is None and tags_data.get("source_capture"):
        source_capture = tags_data["source_capture"]
    if source_capture is not None:
        src = Path(source_capture)
        if src.is_file():
            refs_out.mkdir(exist_ok=True)
            ref_capture_rel = f"references/photo{src.suffix.lower()}"
            shutil.copy2(src, output_dir / ref_capture_rel)

    ref_canny_rel: Optional[str] = None
    if canny is None and tags_data.get("canny"):
        canny = tags_data["canny"]
    if canny is not None:
        cny = Path(canny)
        if cny.is_file():
            refs_out.mkdir(exist_ok=True)
            ref_canny_rel = f"references/canny{cny.suffix.lower()}"
            shutil.copy2(cny, output_dir / ref_canny_rel)

    # Masks
    mask_files = _discover_masks(masks_dir)
    if not mask_files:
        raise ValueError(f"no mask files found in {masks_dir}")

    island_boxes = islands_source_boxes(masks_dir)
    include_bg = include_background or bool(tags_data.get("background", False))
    regions: List[Dict[str, Any]] = []
    seen_ids: Dict[str, Path] = {}
    tag_members: Dict[str, List[str]] = {}
    union = np.zeros((ph, pw), dtype=np.uint16) if include_bg else None

    slice_index = 1 if include_bg else 0
    for mask_path in mask_files:
        if slice_index >= MAX_REGIONS:
            raise ValueError(
                f"pack exceeds the {MAX_REGIONS}-slice Texture2DArray cap (D4)"
            )

        raw = _load_grayscale(mask_path)
        frame = mask_frame or surface_size
        mask = _normalise_mask(raw, pw, ph, feather_px=feather_px, surface_size=frame)
        bbox, centroid, area_px = _bbox_and_centroid(mask)

        meta = _resolve_region_meta(mask_path, z_default=slice_index, tags_regions=tags_regions)
        region_id = meta["id"]
        if region_id in seen_ids:
            raise ValueError(
                f"duplicate region id {region_id!r} "
                f"(mask {mask_path.name} collides with {seen_ids[region_id].name})"
            )
        seen_ids[region_id] = mask_path

        for tag in meta["tags"]:
            tag_members.setdefault(_sanitize_id(str(tag)), []).append(region_id)

        out_name = f"{slice_index:03d}_{region_id}.png"
        out_path = masks_out / out_name
        cv2.imwrite(str(out_path), mask)

        if union is not None:
            union += mask  # uint16 saturation-safe accumulation

        region: Dict[str, Any] = {
            "id": region_id,
            "mask": f"masks/{out_name}",
            "label": meta["label"],
            "bbox": bbox,
            "centroid": centroid,
            "area_px": area_px,
            "parent": meta["parent"],
            "z": int(meta["z"]),
        }
        box = meta.get("source_box") or island_boxes.get(mask_path.name)
        if box:
            region["source_box"] = _map_box(box, (raw.shape[1], raw.shape[0]), frame, (pw, ph))
        regions.append(region)
        slice_index += 1

    if include_bg and union is not None:
        bg_mask = np.clip(255 - np.minimum(union, 255).astype(np.int16), 0, 255).astype(np.uint8)
        if feather_px > 0:
            ksize = max(3, feather_px * 2 + 1)
            bg_mask = cv2.GaussianBlur(bg_mask, (ksize, ksize), feather_px / 2.0)
        bbox, centroid, area_px = _bbox_and_centroid(bg_mask)
        bg_name = "000_background.png"
        cv2.imwrite(str(masks_out / bg_name), bg_mask)
        regions.insert(0, {
            "id": "background",
            "mask": f"masks/{bg_name}",
            "label": "background",
            "bbox": bbox,
            "centroid": centroid,
            "area_px": area_px,
            "parent": None,
            "z": 0,
        })
        tag_members.setdefault("background", []).append("background")

    # Groups: named ones (members cut to known region ids), then the region tags.
    known = set(seen_ids.keys()) | ({"background"} if include_bg else set())
    group_members: Dict[str, List[str]] = {}
    for g in tags_groups:
        gid = g.get("id")
        members = [m for m in g.get("members", []) if m in known]
        if gid and members:
            group_members.setdefault(_sanitize_id(str(gid)), []).extend(members)
    for gid, members in tag_members.items():
        group_members.setdefault(gid, []).extend(members)
    groups: List[Dict[str, Any]] = [
        {"id": gid, "members": list(dict.fromkeys(members))} for gid, members in group_members.items()
    ]

    pack: Dict[str, Any] = {
        "version": PACK_VERSION,
        "projector_resolution": [pw, ph],
        "source_capture": ref_capture_rel,
        "surface": surface_rel,
        "regions": regions,
        "region_count": len(regions),
        "groups": groups,
    }
    if surface_lit_rel:
        pack["surface_lit"] = surface_lit_rel
    if ref_canny_rel:
        pack["references"] = {"canny": ref_canny_rel}

    with open(output_dir / "pack.json", "w") as f:
        json.dump(pack, f, indent=2)

    return pack


DEPTH_FILE = "depth.png"  # mirror of render-core/src/surface.rs::DEPTH_FILE
RELIEF_FILE = "relief.png"  # mirror of render-core/src/surface.rs::RELIEF_FILE


def attach_depth(pack_dir: PathLike, depth: PathLike, size: Optional[Tuple[int, int]] = None,
                 relief: Optional[PathLike] = None) -> Path:
    """Put a depth map into a pack as ``depth.png`` (16 bits kept), resized to
    *size* (the projector resolution; default the pack's own), and with it the
    show's relief map as ``relief.png`` (``wzrd.depth_tune``; a pack's earlier one
    is removed without it, since it belonged to the depth map being replaced). The
    engine picks both up at its next plan build."""
    pack_dir = Path(pack_dir)
    if size is None:
        manifest = json.loads((pack_dir / "pack.json").read_text())
        size = tuple(manifest["projector_resolution"])
    for src, name in ((depth, DEPTH_FILE), (relief, RELIEF_FILE)):
        if src is None:
            (pack_dir / name).unlink(missing_ok=True)
            continue
        arr = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(f"could not read {name[:-4]} map {src}")
        if arr.ndim == 3:
            arr = arr[..., 0]
        if (arr.shape[1], arr.shape[0]) != tuple(size):
            arr = cv2.resize(arr, tuple(size), interpolation=cv2.INTER_LINEAR)
        tmp = pack_dir / f".{name}.tmp.png"
        cv2.imwrite(str(tmp), arr)
        tmp.replace(pack_dir / name)
    return pack_dir / DEPTH_FILE


def packs_from_crop(packs_root: PathLike, crop: PathLike) -> list[Path]:
    """The packs under *packs_root* built from *crop* (their ``surface_lit.png``
    has its pixels): the ones a depth map of that crop belongs in."""
    want = cv2.imread(str(crop), cv2.IMREAD_COLOR)
    if want is None:
        return []
    hits = []
    for lit in sorted(Path(packs_root).glob("*/surface_lit.png")):
        have = cv2.imread(str(lit), cv2.IMREAD_COLOR)
        if have is not None and have.shape == want.shape and np.array_equal(have, want):
            hits.append(lit.parent)
    return hits


def scene_pack(show_dir: PathLike) -> Optional[Path]:
    """The pack folder a show's ``scene.json`` plays (``show_dir / scene["pack"]``,
    not resolved and not checked for a ``pack.json``). None when the show has no
    ``scene.json`` or it names no pack. A ``scene.json`` that isn't JSON raises
    ``ValueError``; each caller decides what that means for it."""
    show_dir = Path(show_dir)
    scene = show_dir / "scene.json"
    if not scene.is_file():
        return None
    pack = json.loads(scene.read_text()).get("pack")
    return show_dir / pack if pack else None


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _cli() -> None:
    p = argparse.ArgumentParser(
        prog="python -m wzrd.pack",
        description="Build a WZRD pack from masks + surface + tags.",
    )
    p.add_argument("masks_dir", help="directory of mask PNGs (or wzrd.islands output)")
    p.add_argument("-o", "--output", required=True, help="output pack directory")
    p.add_argument("--surface", help="path to darkened/aligned surface image")
    p.add_argument("--tags", help="tags JSON mapping mask filenames → semantic info")
    p.add_argument("--projector-resolution", help="WxH override, e.g. 1920x1080")
    p.add_argument("--source-capture", help="original photo (copied into references/)")
    p.add_argument("--canny", help="optional canny/edge aid (copied into references/)")
    p.add_argument("--feather", type=int, default=1, help="mask feather radius in px (default: 1)")
    p.add_argument("--background", action="store_true",
                   help="auto-generate 000_background.png as the complement of all masks")
    args = p.parse_args()

    projector_resolution = None
    if args.projector_resolution:
        try:
            w_s, h_s = args.projector_resolution.lower().split("x")
            projector_resolution = (int(w_s), int(h_s))
        except ValueError:
            p.error("--projector-resolution must look like 1920x1080")

    pack = build_pack(
        masks_dir=args.masks_dir,
        output_dir=args.output,
        surface=args.surface,
        tags=args.tags,
        projector_resolution=projector_resolution,
        source_capture=args.source_capture,
        canny=args.canny,
        feather_px=args.feather,
        include_background=args.background,
    )
    pw, ph = pack["projector_resolution"]
    print(f"wrote pack to {args.output}: {pack['region_count']} regions @ {pw}x{ph}")


if __name__ == "__main__":
    _cli()
