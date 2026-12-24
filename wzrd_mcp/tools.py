"""MCP tool wrappers that bridge MCP ↔ wzrd functions.

Each tool: resolve inputs (URL/path → local) → call wzrd → write outputs (the
setup steps into the show's folder, `project.py`; `texture_flow` into the media
library, `library.output_path`) → return local paths. Logging,
error wrapping and the text-only result come from `server.tool()`.

Descriptions carry the contract (arguments, ranges, traps); the craft — which
tool when, recipes, prompt formulas — lives in the skills (`skills/`).
"""

from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
import shutil
from shutil import copyfile
from tempfile import mkdtemp
from typing import Annotated, Any, Literal, Optional

from fastmcp import Context
from fastmcp.exceptions import ToolError
from pydantic import Field

from . import jobs, library, netwait, project, provenance, textureflow_local, tf_queue, tf_spec
from ._keepalive import with_keepalive
from ._log import log_progress
from .compat import normalize_scene, pack_regions
from .file_io import resolve_input_async
from .media_tools import attach_clip
from .server import tool


# ---------------------------------------------------------------------------
# The locked project canvas (C1, D7)
# ---------------------------------------------------------------------------
def _canvas(**sizing: Any) -> Optional[tuple[int, int]]:
    """The active project's canvas, refusing explicit sizing args that would fight it."""
    size = project.canvas()
    if size:
        given = sorted(k for k, v in sizing.items() if v not in (None, 0))
        if given:
            raise ToolError(
                f"project {project.active_project()!r} has a locked canvas {size[0]}x{size[1]}; "
                f"omit {', '.join(given)} — outputs are conformed to the canvas"
            )
    return size


WHOLE_CANVAS_REGION = "wall"


def _whole_canvas_mask(size: Optional[tuple[int, int]], surface: Optional[str]) -> str:
    """A white mask the size of the canvas (else of the surface image): the one region
    of a show built without a segmentation map."""
    from PIL import Image

    if not size and surface:
        size = Image.open(surface).size
    if not size:
        raise ToolError("no masks and no canvas or surface_image to size a whole-canvas region by")
    path = Path(mkdtemp(prefix="wzrd_wall_")) / f"{WHOLE_CANVAS_REGION}.png"
    Image.new("L", size, 255).save(path)
    return str(path)


def _check_canvas_image(path: str, size: tuple[int, int], what: str) -> None:
    from PIL import Image

    with Image.open(path) as im:
        got = im.size
    if got != tuple(size):
        raise ToolError(
            f"{what} is {got[0]}x{got[1]}, not the project canvas {size[0]}x{size[1]} — "
            f"make it in this project (rectify_surface conforms to the canvas)"
        )


# ---------------------------------------------------------------------------
# Surface preparation
# ---------------------------------------------------------------------------
def _surface_run(folder: Path) -> str:
    """A fresh `YYYYmmdd-HHMMSS[-n]` run id with none of its three files taken."""
    base, n = project.stamp(), 1
    run = base
    while any((folder / f"{run}_{k}.png").exists() for k in ("lit", "surface", "ambient")):
        n += 1
        run = f"{base}-{n}"
    return run


_CORNERS_DOC = ("Manual quad in the lit photo: 4 normalised [x, y] (0-1; a corner the light runs past the "
                "photo may lie a little outside), TL, TR, BR, BL — used exactly as given (no margin). "
                "Omit = auto-detect. A result's `corners` round-trip here.")
_CornersArg = Annotated[
    Optional[list[Annotated[list[float], Field(min_length=2, max_length=2)]]],
    Field(min_length=4, max_length=4, description=_CORNERS_DOC),
]


@tool(title="Rectify surface", tags={"surface"}, project_arg=True, app_only=True)
async def rectify_surface(
    lit_photo: str,
    ambient_photo: Optional[str] = None,
    corners: _CornersArg = None,
    margin: float = 0.0,
    min_projection_fraction: float = 0.10,
    max_brightness: float = 0.20,
    detail_boost: float = 1.15,
    chroma_correction: float = 0.5,
    gradient_source: float = 0.5,
    guide_fraction: float = 0.04,
    ctx: Optional[Context] = None,
) -> dict:
    """Venue photos → the show's three surface images, one run in surfaces/: <run>_lit.png (rectified lit crop), <run>_surface.png (dark colour-corrected surface), <run>_ambient.png (aligned ambient photo).

    The projector's lit quad in the lit photo (full white projected) is
    rectified to exactly the project canvas (legacy project: 1920x1080).
    With an ambient photo (same view, room lit) it also helps find the quad,
    and is aligned to the lit crop and darkened; without one the lit crop is
    darkened and surface_ambient is null. An auto-detected run returns
    `detection` (confidence 0-1, operator-worded warnings), else null. The app pins the keepers (surface_lit, surface,
    surface_ambient); re-run with nudged `corners` when detection is off. A
    photo with no projector throw in it works with `corners` as a plain crop:
    a canvas-shaped rectangle maps onto the canvas without a stretch.

    Args:
        lit_photo: Photo with the projector showing full white, or any photo when `corners` are given (whole frame — import_photos(conform=false)).
        ambient_photo: Optional photo of the same view with the room lit.
        margin: Auto-detect only: shrink the detected quad inward by this fraction (0-0.1). 0 = the light's edge itself.
        min_projection_fraction: Auto-detect only: the lit area's minimum share of the photo.
        max_brightness: Darkening luminance ceiling (0.0-1.0). Lower = darker surface.
        detail_boost: Darkening detail amplification (1 = keep).
        chroma_correction: How much colour drops with luminance (0 = keep colour, 1 = proportional).
        gradient_source: Tone-curve weighting: 0 = raw-luminance edges, 1 = fine texture.
        guide_fraction: Base/detail split radius as a fraction of the short side.
    """
    from wzrd.prepare_surface import rectify_surface as _rectify

    size = project.canvas() or (1920, 1080)
    coros = [resolve_input_async(lit_photo, suffix=".png")]
    if ambient_photo:
        coros.append(resolve_input_async(ambient_photo, suffix=".png"))
    resolved = await asyncio.gather(*coros)
    log_progress("rectify_surface", "rectify → align → darken" if ambient_photo else "rectify → darken")
    try:
        res = await asyncio.to_thread(
            _rectify, resolved[0], resolved[1] if ambient_photo else None,
            output_size=size, corners=corners, margin=margin,
            min_projection_fraction=min_projection_fraction, max_brightness=max_brightness,
            detail_boost=detail_boost, guide_fraction=guide_fraction,
            chroma_correction=chroma_correction, gradient_source=gradient_source,
        )
    except ValueError as exc:  # no lit quad found, bad corners
        raise ToolError(f"{exc} — pass corners= (TL, TR, BR, BL, normalised) to set the quad by hand")

    folder = project.kind_dir(project.SURFACES)
    run = _surface_run(folder)
    paths = {k: folder / f"{run}_{k}.png" for k in ("lit", "surface", "ambient")}

    def save() -> None:
        res["lit"].save(paths["lit"])
        res["surface"].save(paths["surface"])
        if res["ambient"] is not None:
            res["ambient"].save(paths["ambient"])

    await asyncio.to_thread(save)
    lit_src = str(Path(lit_photo).expanduser().resolve()) if not lit_photo.startswith("http") else None
    amb_src = (str(Path(ambient_photo).expanduser().resolve())
               if ambient_photo and not ambient_photo.startswith("http") else None)
    ambient_out = str(paths["ambient"]) if res["ambient"] is not None else None
    parents = {str(paths["lit"]): lit_src, str(paths["surface"]): amb_src or lit_src}
    if ambient_out:
        parents[ambient_out] = amb_src
    return {
        "run": run,
        "surface_lit": str(paths["lit"]),
        "surface": str(paths["surface"]),
        "surface_ambient": ambient_out,
        "corners": res["corners"],
        "manual_corners": res["manual_corners"],
        "detection": res["detection"],
        "align": res["align"],
        "size": list(res["size"]),
        # The quad actually rectified goes into every output's record (top level
        # and args), so a trial reloaded from an auto run still has its corners.
        "_provenance": {
            "parent": {k: v for k, v in parents.items() if v},
            "args": {"corners": res["corners"], "manual_corners": res["manual_corners"]},
            "record": {"corners": res["corners"], "manual_corners": res["manual_corners"],
                       "run": run, "align": res["align"], "detection": res["detection"]},
        },
    }


@tool(title="Estimate photo tilt", tags={"surface"}, read_only=True, app_only=True)
async def estimate_tilt(photo: str, ctx: Optional[Context] = None) -> dict:
    """How far a photo is rolled off level, from its straight lines (gutters, string courses, window rows); writes nothing. Returns `angle` (degrees to rotate it counter-clockwise to level it), `confidence` (0-1 share of the line evidence agreeing; 0 = no estimate, below ~0.25 a weak hint) and `lines` (segments that voted).

    Args:
        photo: The photo, as the wizard shows it (EXIF orientation applied).
    """
    from wzrd.level import estimate_tilt as _estimate

    path = await resolve_input_async(photo, suffix=".png")
    return await asyncio.to_thread(_estimate, path)


@tool(title="Snap to the light", tags={"surface"}, read_only=True, app_only=True)
async def snap_to_light(
    lit_photo: str,
    corners: _CornersArg = None,
    ambient_photo: Optional[str] = None,
    min_projection_fraction: float = 0.10,
    ctx: Optional[Context] = None,
) -> dict:
    """Find the projector's light in the lit photo and return its quad; writes nothing. With `corners` (a rough quad the operator dragged) the search stays near it and snaps it onto the light's edges.

    Returns `corners` (normalised TL, TR, BR, BL; may lie a little outside 0-1
    where the light runs off the photo), `confidence` (0-1; below 0.4 the
    finder is unsure), `warnings` (operator-worded), `method` and per-side
    `side_support`. With corners the result is never an error: if no edge is
    found near them they come back unchanged with confidence 0.

    Args:
        lit_photo: Photo with the projector showing full white (whole frame).
        ambient_photo: Optional photo of the same view with the projector off; the light that changed between the two is the strongest evidence.
        min_projection_fraction: Without corners: the light's minimum share of the photo.
    """
    import cv2

    from wzrd.detect import manual_corners_to_pixels
    from wzrd.throw import find_throw

    coros = [resolve_input_async(lit_photo, suffix=".png")]
    if ambient_photo:
        coros.append(resolve_input_async(ambient_photo, suffix=".png"))
    resolved = await asyncio.gather(*coros)

    def run() -> dict:
        lit = cv2.imread(str(resolved[0]))
        if lit is None:
            raise ToolError(f"Could not read the lit photo: {lit_photo}")
        amb = cv2.imread(str(resolved[1])) if ambient_photo else None
        h, w = lit.shape[:2]
        try:
            seed = manual_corners_to_pixels(corners, (w, h)) if corners else None
        except ValueError as exc:
            raise ToolError(str(exc))
        found = find_throw(lit, ambient=amb, seed=seed, min_projection_fraction=min_projection_fraction)
        if found is None:
            raise ToolError("Couldn't find the projector's light in the photo: drag the corners roughly into "
                            "place and snap again, or crop a rectangle")
        return found.as_dict((w, h))

    return await asyncio.to_thread(run)


# ---------------------------------------------------------------------------
# Regions (islands)
# ---------------------------------------------------------------------------
@tool(title="Extract color regions", tags={"regions"}, project_arg=True, app_only=True)
async def extract_color_regions(
    image: str,
    max_colors: int = 8,
    min_area_fraction: float = 0.01,
    surface_image: Optional[str] = None,
    output_min_size: int = 512,
    delta_e_threshold: float = 5.0,
    background_threshold: float = 15.0,
    merge_same_color: bool = True,
    standardize_output_aspect: bool = True,
    ctx: Optional[Context] = None,
) -> dict:
    """Split a flat-color segmentation map into region masks ("islands"), each with its bounding box on the canvas.

    Input is usually a solid-color segmentation map of the surface (black =
    background). Per region: `region_mask` (full canvas — for
    build_pack), `region_crop_mask` + `region_surface_image` (cut to the
    region's box — the diffusion_mask / reference for content made for that
    region), `source_box`, `aspect_ratio`, `color` (the map's hex) and
    `area_fraction` (share of the canvas). A map at another size than the surface (or the project
    canvas) is uncropped into it — uniform scale, never stretched. Each
    region's `source_box` is its box on the canvas, padded to a Nano Banana
    native aspect: render that region's keyframes/videos from its
    region_surface_image at that aspect and they fit the box exactly.

    Args:
        image: Path or URL of the segmentation map.
        max_colors: Upper cap on distinct colors kept.
        min_area_fraction: Minimum region size as fraction of the image.
        surface_image: Optional surface image to also cut matching per-region surface crops from.
        output_min_size: Minimum output dimension in pixels for each crop.
        delta_e_threshold: CIELAB deltaE for merging similar colors. Lower = splits subtler differences.
        background_threshold: CIELAB deltaE from the background below which pixels count as background.
        merge_same_color: Combine disconnected blobs of the same color into one region.
        standardize_output_aspect: Pad crops to the nearest standard aspect (1:1, 3:2, 4:3, 16:9, 21:9, …; masks pad black, surface crops extend from source pixels).
    """
    from wzrd.islands import extract_color_regions as _extract_color_regions

    size = project.canvas()
    coros = [resolve_input_async(image, suffix=".png")]
    if surface_image:
        coros.append(resolve_input_async(surface_image, suffix=".png"))
    resolved = await asyncio.gather(*coros)
    if size and surface_image:
        _check_canvas_image(resolved[1], size, "surface_image")
    out_dir = project.output_dir("extract_color_regions", kind=project.REGIONS)
    regions, output_dir = await asyncio.to_thread(
        _extract_color_regions,
        image=resolved[0], output_dir=out_dir, max_colors=max_colors,
        min_area_fraction=min_area_fraction, surface=resolved[1] if surface_image else None,
        output_min_size=output_min_size, delta_e_threshold=delta_e_threshold,
        background_threshold=background_threshold, merge_same_color=merge_same_color,
        standardize_output_aspect=standardize_output_aspect, frame_size=size,
    )
    return _published_regions(regions, Path(output_dir))


# The setup wizard's unfinished work per show (every step's draft: the surface
# run and its corners, the prompt being edited, region edits, ids, labels), so
# closing the app never loses it. Paths inside the show are stored relative to
# it ("@show/<rel>"), so a "Save as" copy points at its own files.
SETUP_STATE_FILE = ".wzrd/setup.json"
_SHOW_PREFIX = "@show/"


def _setup_paths(value: Any, fn) -> Any:
    if isinstance(value, dict):
        return {k: _setup_paths(v, fn) for k, v in value.items()}
    if isinstance(value, list):
        return [_setup_paths(v, fn) for v in value]
    return fn(value) if isinstance(value, str) else value


@tool(title="Setup wizard state", tags={"setup"}, project_arg=True, app_only=True)
async def setup_state(state: Optional[dict] = None, ctx: Optional[Context] = None) -> dict:
    """The setup wizard's saved state for the show: with `state`, saves it (replacing the last); without, returns it.

    Returns `state` (null when none was saved) and `missing`: the absolute paths
    in it whose files are gone (trashed, moved), so the app can drop what
    depended on them.

    Args:
        state: Any JSON object; absolute paths inside the show are stored relative to it.
    """
    import json

    from wzrd.utils import write_text_atomic

    root = project.project_dir()
    file = root / SETUP_STATE_FILE
    base = str(root) + os.sep
    if state is not None:
        rel = _setup_paths(state, lambda v: _SHOW_PREFIX + v[len(base):] if v.startswith(base) else v)
        file.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(file, json.dumps(rel), file.with_suffix(".tmp"))
        return {"saved": str(file)}
    if not file.exists():
        return {"state": None, "missing": []}
    try:
        stored = json.loads(file.read_text())
    except ValueError:
        return {"state": None, "missing": []}
    missing: list[str] = []

    def expand(v: str) -> str:
        if v.startswith(_SHOW_PREFIX):
            v = base + v[len(_SHOW_PREFIX):]
        if v.startswith(os.sep) and len(v) < 1024 and "\n" not in v and not os.path.exists(v):
            missing.append(v)
        return v

    return {"state": _setup_paths(stored, expand), "missing": sorted(set(missing))}


def _trash_files(files: list[Path]) -> int:
    """Soft-delete (30 min trash, restorable) and drop the folders left empty."""
    files = [f for f in files if f.is_file()]
    if files:
        library.delete([str(f) for f in files], siblings=False)
    for d in sorted({f.parent for f in files}, key=lambda p: len(p.parts), reverse=True):
        while (d.is_dir() and d.name not in (project.REGIONS, project.PACKS)
               and all(c.name == ".DS_Store" for c in d.iterdir())):
            shutil.rmtree(d)
            d = d.parent
    return len(files)


def _pinned_paths() -> set[Path]:
    """Files the show uses: its pinned assets and every clip in its decks (the alignment clip sits in surfaces/)."""
    import json

    from . import assets

    keep = {Path(a["path"]).resolve() for a in assets.list_assets().values() if a.get("exists")}
    try:
        decks = json.loads((project.project_dir() / "decks.json").read_text())
    except (OSError, ValueError):
        decks = {}
    keep |= {Path(p).resolve() for p in _strings(decks) if p.startswith(os.sep)}
    return keep


def _strings(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [value] if isinstance(value, str) else []


def _unpinned_in(folder: Path, keep: set[Path]) -> list[Path]:
    """Every file in *folder* (recursively, hidden ones left alone) that isn't kept."""
    if not folder.is_dir():
        return []
    return [f for f in folder.rglob("*")
            if f.is_file() and not any(p.startswith(".") for p in f.relative_to(folder).parts)
            and f.resolve() not in keep]


@tool(title="Tidy setup step", tags={"setup"}, project_arg=True, app_only=True)
async def tidy_setup(
    step: Literal["surface", "segmentation", "regions"],
    regions_dir: Optional[str] = None,
    ids: Optional[list[str]] = None,
    labels: Optional[list[str]] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """After a setup step is locked in, keep only what it locked in: every other trial in its folder goes to the trash (30 min, restorable), so the show's folders hold just the final assets.

    - `surface`: surfaces/ keeps the files pinned as assets (surface_lit, surface, surface_ambient).
    - `segmentation`: segmentation/ keeps the pinned map.
    - `regions` (after a build the scene took): the run that was built (`regions_dir`) becomes
      regions/<pack>/ (its current regions only, renumbered, `id` + `label` in islands.json);
      every other run, and packs/ the scene no longer uses, go. regions/auto/ keeps the current
      pack's cut-outs. Returns that run as extract_color_regions does, plus `ids`, `labels`.

    Returns `trashed` (file count) and, for regions, the new run.

    Args:
        step: The step just locked in.
        regions_dir: `regions`: the run the pack was built from.
        ids: `regions`: the region ids, parallel to the run's regions.
        labels: `regions`: their labels, parallel ("" = none).
    """
    from wzrd.islands import compact_run
    from wzrd.pack import scene_pack

    root = project.project_dir()
    if step in ("surface", "segmentation"):
        folder = root / (project.SURFACES if step == "surface" else project.SEGMENTATION)

        def run() -> int:
            keep = _pinned_paths()
            if not any(p.is_relative_to(folder.resolve()) for p in keep):
                return 0  # nothing locked in here: keep the trials rather than empty the folder
            return _trash_files(_unpinned_in(folder, keep))

        return {"trashed": await asyncio.to_thread(run)}

    if not regions_dir:
        raise ToolError("step='regions' needs regions_dir (the run the pack was built from)")
    pack_dir = scene_pack(root)
    pack_dir = pack_dir.resolve() if pack_dir else None
    if not pack_dir or not (pack_dir / "pack.json").is_file():
        raise ToolError("scene.json names no pack: build first")
    src = Path(regions_dir).expanduser().resolve()
    regions_root = (root / project.REGIONS).resolve()
    if not src.is_relative_to(regions_root) or not (src / "islands.json").is_file():
        raise ToolError(f"{regions_dir} is not a regions run of this show")

    def run() -> dict:
        dest = regions_root / pack_dir.name
        tmp = regions_root / f".{pack_dir.name}.tidy"
        if tmp.exists():
            shutil.rmtree(tmp)
        entries = compact_run(src, tmp, ids, labels)
        auto = regions_root / "auto"
        stale = [f for f in _unpinned_in(regions_root, _pinned_paths())
                 if not (f.is_relative_to(auto) and f.name.startswith(f"{pack_dir.name}_"))]
        packs_root = (root / project.PACKS).resolve()
        if pack_dir.is_relative_to(packs_root):
            stale += [f for f in _unpinned_in(packs_root, set()) if not f.resolve().is_relative_to(pack_dir)]
        trashed = _trash_files(stale)
        if dest.exists():  # only hidden files can be left in it
            shutil.rmtree(dest)
        tmp.rename(dest)
        return {"trashed": trashed, "entries": entries, "dest": dest}

    out = await asyncio.to_thread(run)
    entries = out["entries"]
    return {**_published_regions(entries, out["dest"]), "trashed": out["trashed"],
            "ids": [e.get("id", "") for e in entries], "labels": [e.get("label", "") for e in entries]}


@tool(title="Load saved regions", tags={"regions"}, project_arg=True, app_only=True)
async def load_pack_regions(segmentation: Optional[str] = None, ctx: Optional[Context] = None) -> dict:
    """The regions of the show's current pack as a new run in regions/, ready for edit_regions and build_pack. The pack itself isn't touched.

    Returns what extract_color_regions returns, plus `pack` (the pack's folder
    name, null when the show has no pack: then no regions), and `ids` + `labels`
    parallel to `regions` (a label is "" when the region has none of its own).

    Args:
        segmentation: The show's segmentation map, for each region's colour.
    """
    import json

    from wzrd.islands import regions_from_pack

    try:
        pack_json = provenance.pack_json()
    except ToolError:
        return {"regions": [], "regions_dir": None, "metadata_path": None, "pack": None, "ids": [], "labels": []}
    pack_dir = pack_json.parent
    manifest = json.loads(pack_json.read_text())
    saved = pack_regions(manifest)
    out = Path(project.output_dir("load_pack_regions", kind=project.REGIONS))
    surface = pack_dir / manifest["surface"] if manifest.get("surface") else None
    regions, ids = await asyncio.to_thread(regions_from_pack, pack_dir, saved, out, surface, segmentation)
    # The engine's own order: the identity sidecar's label over the manifest's.
    # A manifest label defaults to the id, which isn't a label anyone gave it.
    overrides = provenance._identity(pack_dir).get("labels") or {}
    by_id = {region["id"]: region for region in saved}
    labels = [overrides.get(i) or by_id[i].get("label") or "" for i in ids]
    return {**_published_regions(regions, out), "pack": pack_dir.name, "ids": ids,
            "labels": ["" if label == i else label for label, i in zip(labels, ids)]}


def _published_regions(regions: list[dict], out: Path) -> dict:
    """A run's `islands.json` entries as the tool result: absolute paths, aspect."""
    published = []
    for r in regions:
        entry: dict[str, Any] = {"source_box": r.get("source_box"), "color": r.get("color"),
                                 "area_fraction": r.get("area_fraction")}
        if "standard_aspect" in r:
            entry["aspect_ratio"] = r["standard_aspect"]
        elif r.get("source_box"):
            entry["aspect_ratio"] = f"{r['source_box']['width'] / r['source_box']['height']:.3f}"
        # region_mask = the full-canvas mask (build_pack); region_crop_mask =
        # the same region cut to its source_box (texture_flow diffusion_mask).
        entry["region_mask"] = str(out / r["region_mask"])
        if "crop_filename" in r:
            entry["region_crop_mask"] = str(out / r["crop_filename"])
        if "surface_filename" in r:
            entry["region_surface_image"] = str(out / r["surface_filename"])
        if "was" in r:
            entry["was"] = str(out / r["was"])
        published.append(entry)
    metadata_file = out / "islands.json"
    return {
        "regions": published,
        "regions_dir": str(out),
        "metadata_path": str(metadata_file) if metadata_file.exists() else None,
    }


@tool(title="Edit color regions", tags={"regions"}, project_arg=True, app_only=True)
async def edit_regions(
    regions_dir: str,
    op: Literal["merge", "fill_holes", "split", "remove", "restore", "assign", "paint"],
    masks: list[str],
    surface_image: Optional[str] = None,
    seal_gap: int = 0,
    max_hole_fraction: Optional[float] = None,
    points: Optional[list[list[int]]] = None,
    color: Optional[str] = None,
    stroke: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """Fix the regions of one extract_color_regions run by hand. Returns the run's regions, as that tool does, plus `changed`.

    An edited region gets new files with its box and crops redone, and names
    the mask it came from in `was`; old files stay in the run, so `restore`
    can undo any edit.

    Args:
        regions_dir: The run's folder (`regions_dir` from extract_color_regions).
        op: `merge` (masks = target, then the regions it takes in), `fill_holes` (one mask; see seal_gap, max_hole_fraction), `split` (one mask, into its disconnected pieces, biggest first, in its place), `remove` (the masks to drop), `restore` (all the masks of an earlier state, in order), `assign` (masks = the target, or none for a new region in `color` at the end: the pieces under `points` move into it; see region_pieces), `paint` (as assign, but every pixel of `stroke` moves, wherever it lands).
        masks: Region mask paths of this run.
        surface_image: The surface to recut the edited regions' surface crops from.
        seal_gap: `fill_holes`: first close cracks up to this many pixels wide, so a hole leaking through one counts.
        max_hole_fraction: `fill_holes`: leave holes bigger than this share of the canvas open.
        points: `assign`: [x, y] canvas pixels, one inside each piece to move (a piece's `seed`).
        color: `assign` / `paint` to a new region: its colour, `#rrggbb`.
        stroke: `paint`: a canvas-size mask (white = painted), e.g. a PNG data URL.
    """
    from wzrd.islands import edit_regions as _edit_regions

    surface = await resolve_input_async(surface_image, suffix=".png") if surface_image else None
    size = project.canvas()
    if size and surface:
        _check_canvas_image(surface, size, "surface_image")
    painted = await resolve_input_async(stroke, suffix=".png") if stroke else None
    regions, changed = await asyncio.to_thread(
        _edit_regions, regions_dir, op, masks, surface=surface, seal_gap=seal_gap, max_hole_fraction=max_hole_fraction,
        points=[(int(x), int(y)) for x, y in points or []], color=color, stroke=painted,
    )
    return {**_published_regions(regions, Path(regions_dir)), "changed": changed}


@tool(title="Pieces of color regions", tags={"regions"}, read_only=True, project_arg=True, app_only=True)
async def region_pieces(regions_dir: str, ctx: Optional[Context] = None) -> dict:
    """Every piece of a run, for picking by click: each disconnected blob of each region, plus colour on the map no region holds (`region` null). Writes nothing.

    Returns `width`, `height`, `blobs` (`{region: mask path | null, area_fraction, box: [x, y, w, h], seed: [x, y]}`) and `labels`: the canvas as little-endian uint32 (0 = nothing, k = blobs[k - 1]), zlib-deflated, base64.

    Args:
        regions_dir: The run's folder (`regions_dir` from extract_color_regions).
    """
    import zlib

    from wzrd.islands import region_blobs

    labels, blobs = await asyncio.to_thread(region_blobs, regions_dir)
    out = Path(regions_dir)
    for b in blobs:
        if b["region"]:
            b["region"] = str(out / b["region"])
    packed = await asyncio.to_thread(lambda: zlib.compress(labels.astype("<u4").tobytes(), 6))
    return {
        "width": int(labels.shape[1]),
        "height": int(labels.shape[0]),
        "blobs": blobs,
        "labels": base64.b64encode(packed).decode(),
    }


@tool(title="Preview a hole fill", tags={"regions"}, read_only=True, project_arg=True, app_only=True)
async def preview_fill_holes(
    regions_dir: str,
    mask: str,
    surface_image: Optional[str] = None,
    seal_gap: int = 0,
    max_hole_fraction: Optional[float] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """What edit_regions `fill_holes` with these settings would add; writes nothing. Returns `added_fraction` (share of the canvas) and `image` (a JPEG data URL cut to the region, additions in white).

    Args:
        regions_dir: The run's folder (`regions_dir` from extract_color_regions).
        mask: The region's mask path.
        surface_image: The surface to draw it on.
        seal_gap: As in edit_regions.
        max_hole_fraction: As in edit_regions.
    """
    from wzrd.islands import preview_fill_holes as _preview

    surface = await resolve_input_async(surface_image, suffix=".png") if surface_image else None
    added, jpeg = await asyncio.to_thread(_preview, regions_dir, mask, surface, seal_gap, max_hole_fraction)
    return {"added_fraction": added, "image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}


# ---------------------------------------------------------------------------
# TextureFlow — our own Modal app `textureflow` (env `wzrd`), deployed from the
# textureflow-lab repo (`deploy.py`; CI redeploys it on every push to its main),
# so renders always run the lab's latest pipeline. `TEXTUREFLOW_APP=wzrd-textureflow`
# falls back to the frozen ComfyUI-graph app (textureflow-lab `comfyui_app/`, kept
# deployed as the rollback). Local files travel as bytes in `files`, URLs pass
# through, the returned mp4 bytes land in the media library (`library.output_path`).
# The tool is generated from the endpoint's published arg spec (`tf_spec`:
# the deployed app's `spec()`, cached, else the vendored snapshot), merged
# with WZRD's own args below. Only caller-set args are sent: the server owns
# the defaults and all validation. `backend="local"` renders the same call on Xander's desktop
# GPU instead (`textureflow_local.py`, $0); the caller always picks — no
# auto-routing, no fallback. Draft → pick → finish (spec 2.2.0): `draft=true`
# renders only the final's first pass; `finish_from=<request_id>` finishes one
# from the bundle the server kept (24 h, on the backend that rendered it), so
# every record keeps `record.textureflow` (request_id, backend, stage, draft).
# Contract: docs/reference/textureflow.md.
# ---------------------------------------------------------------------------
_TF_MEDIA = ("images", "control_input", "diffusion_mask")
_TF_BACKENDS = ("modal", "local")
_TF_USD_PER_S = 3.03 / 3600  # Modal RTX PRO 6000 list price (textureflow-lab deploy.py GPU)
_TF_EST_FULL_USD = 0.20  # pre-call guess, defaults (~3–4 min warm)
_TF_EST_QUICK_USD = 0.03  # pre-call guess, no upscale passes
_TF_EST_DRAFT_USD = 0.10  # pre-call guess, draft=true: the final's first pass ≈ half a full render
_TF_EST_FINISH_USD = 0.10  # pre-call guess, finish_from: the full render minus its first pass


def _tf_pack_media(args: dict) -> dict[str, bytes]:
    """Swap local paths in the media args for keys into a `files` dict.

    URLs are left as-is (the server downloads them). Keys are basenames, made
    unique, so the server sees the original file names; photos go upright
    (HEIC decoded, EXIF rotation applied — the server would ignore both).
    """
    from wzrd.utils import upright_copy

    files: dict[str, bytes] = {}

    def pack(ref: str) -> str:
        if ref.startswith(("http://", "https://")):
            return ref
        path = Path(ref).expanduser()
        if not path.is_file():
            raise ToolError(f"texture_flow: {ref!r} is neither an http(s) URL nor an existing local file")
        src = Path(upright_copy(path))
        key, n = f"{path.stem}{src.suffix}", 2
        while key in files:
            key, n = f"{path.stem}_{n}{src.suffix}", n + 1
        files[key] = src.read_bytes()
        return key

    for name in _TF_MEDIA:
        if name in args:
            v = args[name]
            args[name] = [pack(x) for x in v] if isinstance(v, list) else pack(v)
    return files


def _tf_backend(backend: Optional[str] = None) -> str:
    """The backend a call renders on: its `backend=`, else $TEXTUREFLOW_BACKEND, else Modal."""
    name = (backend or os.getenv("TEXTUREFLOW_BACKEND") or "modal").strip().lower()
    if name not in _TF_BACKENDS:
        raise ToolError(f"texture_flow: backend={name!r} — use 'modal' (default) or 'local' (the desktop GPU)")
    return name


def _tf_source(request_id: str) -> Optional[dict]:
    """The library's render whose server `request_id` is *request_id* (a draft to finish):
    `{id, path, record}` (`path` = its mp4 if still on disk, else None), or None when no
    record here has it (rendered from another machine, or before records kept the id)."""
    row = library.query_one(
        "SELECT id, record FROM renders WHERE kind='wzrd' AND tool='texture_flow' "
        "AND json_extract(record, '$.textureflow.request_id')=? ORDER BY created DESC LIMIT 1", (request_id,))
    if not row:
        return None
    f = library.query_one("SELECT path FROM files WHERE render_id=? AND variant='master' AND missing=0 "
                          "ORDER BY mtime DESC LIMIT 1", (row["id"],))
    return {"id": row["id"], "path": f["path"] if f else None, "record": library._loads(row["record"], {})}


def _tf_finish_backend(request_id: str, source: Optional[dict], backend: Optional[str], strict: bool = True) -> str:
    """A finish runs where its draft's bundle lives: the source record's backend. An explicit
    `backend=` that contradicts it is refused (the other backend has no such bundle)."""
    recorded = ((source or {}).get("record", {}).get("textureflow") or {}).get("backend")
    if strict and recorded and backend and _tf_backend(backend) != recorded:
        raise ToolError(f"texture_flow: draft {request_id} was rendered on backend={recorded!r} and its "
                        f"bundle only lives there — drop backend= or pass {recorded!r}")
    return _tf_backend(recorded or backend)


def _tf_estimate(args: dict) -> float:
    finish = args.get("finish_from")
    backend = (_tf_finish_backend(finish, _tf_source(finish), args.get("backend"), strict=False) if finish
               else _tf_backend(args.get("backend")))
    if backend == "local":
        return 0.0  # our own GPU: free, never held against the spend cap
    if finish:
        return _TF_EST_FINISH_USD
    if args.get("draft"):
        return _TF_EST_DRAFT_USD
    quick = args.get("use_upscale") is False and args.get("upscale_esrgan") is False
    return _TF_EST_QUICK_USD if quick else _TF_EST_FULL_USD


jobs.ESTIMATORS["texture_flow"] = _tf_estimate


_tf_target = tf_spec.target


# WZRD-owned part of the tool description (between the spec's summary and the Args).
_TF_INTRO = """\
Load skill `textureflow` first: setups, style recipes, the draft → finish loop.
Omit an argument to get the server default; media args take a local path or URL.
The reply's preview videos (first_pass_video, control_signal_preview,
mapping_motion_preview) are scratch under the library's .wzrd/intermediates/."""

# Docs of WZRD's own args (hand-written params of `_texture_flow`), and notes
# appended to spec args where WZRD changes their meaning.
_TF_OWN_DOCS = {
    "region": 'The region id or "group:<id>" this output is for: recorded with the render, so the app files it under that target.',
    "allow_over_cap": "Only after Xander OKs it: run even though it takes the project past its spend cap.",
    "playable": "Also write the engine-playable clip (DXV) beside the mp4 (`clip` in the reply).",
    "recipe": "A style recipe name (list_recipes): its style images and settings become the defaults; every argument you pass wins. It renders at the size it was saved with: pass output_width/output_height for this target's size (the region's aspect; density for the content scale), and control_input or diffusion_mask for the target.",
    "backend": '"modal" (WZRD\'s Modal GPU: paid, counts toward the spend cap) or "local" (Xander\'s desktop RTX 3090: $0, slower, same args and outputs; fails in ~2 s when the desktop is off). Omitted = $TEXTUREFLOW_BACKEND, else "modal". Xander picks it: never switch backends on your own or retry a failed call on the other one.',
}
_TF_NOTES = {"images": "Required unless a recipe supplies them."}
# Added to the description when the endpoint's spec has `finish_from` (spec ≥ 2.2.0).
_TF_FINISH_INTRO = """\
Draft → pick → finish: candidates with draft=true at the final's settings, then
finish_from="<request_id>" alone (both args say what may be set)."""
_TF_FINISH_NOTES = {"images": "Required unless a recipe supplies them or finish_from is set."}


class _TfCall:
    """One texture_flow call's resolved inputs (shared by a fresh call and a re-adopted local job)."""

    def __init__(self, args: dict, sent: dict, backend: str, finish: Optional[str], source: Optional[dict],
                 recipe: Optional[str], region_info: dict, warnings: list[str], playable: Any):
        self.args, self.sent, self.backend, self.finish = args, sent, backend, finish
        self.source, self.recipe, self.region_info, self.warnings, self.playable = source, recipe, region_info, warnings, playable
        self.moved = False  # the operator moved it to the other backend while it was queued

    @property
    def eta_args(self) -> dict:
        """What the ETA model reads: a finish renders at its draft's resolved params."""
        base = ((self.source or {}).get("record", {}).get("textureflow") or {}).get("params") or {}
        return {**base, **self.sent, **({"finish_from": self.finish, "draft": False} if self.finish else {})}

    @property
    def label(self) -> str:
        if self.finish:
            return f"finish {self.finish}"
        if self.recipe:
            return f"recipe {self.recipe}"
        if self.sent.get("prompt"):
            return str(self.sent["prompt"])[:80]
        imgs = self.sent.get("images") or []
        return Path(str(imgs[0])).name if imgs else "texture_flow"


def _tf_prepare(region: Optional[str] = None, playable: Any = True, recipe: Optional[str] = None,
                backend: Optional[str] = None, **spec_args: Any) -> _TfCall:
    """Validate + resolve a call's args (recipe, finish routing, region) — no I/O beyond the library."""
    args = {k: v for k, v in spec_args.items() if v is not None}
    for k in ("allow_over_cap", "ctx"):
        args.pop(k, None)
    images = args.get("images")
    finish = args.get("finish_from") or None
    if not finish:
        args.pop("finish_from", None)  # "" = unset
    warnings: list[str] = []
    source = None  # the draft being finished, when this library has its record
    if finish:
        given = [k for k in _TF_MEDIA if k in args] + (["recipe"] if recipe else [])
        if given:
            raise ToolError(f"texture_flow: finish_from takes no {', '.join(given)} — the draft's own inputs "
                            "and settings are reused; only finish settings (upscale, output size, codec, …) may be set")
        source = _tf_source(finish)
        backend = _tf_finish_backend(finish, source, backend)
    else:
        backend = _tf_backend(backend)
        if recipe:
            from .recipe_tools import apply_recipe

            args = apply_recipe(recipe, args, warnings)
        elif not images:
            raise ToolError("texture_flow needs images= (style images) or recipe=")
    region_info = provenance.region_meta(region) if region else {}
    return _TfCall(args, dict(args), backend, finish, source, recipe, region_info, warnings, playable)


_MODAL_HOST = "api.modal.com"
_TF_PROGRESS_DICT = "textureflow-progress"  # Modal Dict the endpoint writes {stage, step, total, t} into (Q5)
# Its lifecycle entries around the render's own stages: started (+cold_start) → stages → saving → done | failed.
_TF_DICT_LIFECYCLE = ("started", "saving", "done", "failed")


async def _tf_modal(args: dict, files: dict, job: Optional[str], ctx: Optional[Context]) -> dict:
    """Spawn on the Modal app and wait; live progress from the Dict when the deployed spec() says so."""
    import modal

    app_name, env = _tf_target()
    mb = sum(len(b) for b in files.values()) / 1e6
    log_progress("texture_flow", f"Rendering on {env}/{app_name} ({len(files)} local file(s), {mb:.1f} MB)...")
    tf = modal.Cls.from_name(app_name, "TextureFlow", environment_name=env)()
    key = job if (job and "progress_dict" in tf_spec.capabilities()) else None
    call = await netwait.through_outages(
        lambda: tf.render.spawn.aio(args=args, files=files, **({"progress_key": key} if key else {})),
        host=_MODAL_HOST, tool="texture_flow",
    )
    jobs.set_remote(jobs.remote_ref("modal", call.object_id), call.cancel.aio)
    tf_queue.report(job, phase="starting" if key else "rendering")
    # Modal keeps rendering whatever we do: a lost connection only means asking for the result again.
    task = asyncio.ensure_future(netwait.through_outages(
        call.get.aio, host=_MODAL_HOST, tool="texture_flow", free=True,
    ))
    if not key:
        return await with_keepalive(task, ctx, "TextureFlow")

    async def follow() -> dict:
        d = modal.Dict.from_name(_TF_PROGRESS_DICT, environment_name=env)
        failed = False
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=1.0)
                if done:
                    return task.result()
                try:
                    v = await d.get.aio(key)
                except Exception as exc:  # noqa: BLE001 — progress is best-effort
                    if not failed:
                        log_progress("texture_flow", f"progress Dict unreadable ({type(exc).__name__}) — estimate only")
                    failed, v = True, None
                name = v.get("stage") if isinstance(v, dict) else None
                if name == "started":  # the container picked the call up (lifecycle entries aren't stages)
                    tf_queue.report(job, phase="starting")
                elif name and name not in _TF_DICT_LIFECYCLE:
                    tf_queue.report(job, stage=name, step=v.get("step"), total=v.get("total"))
        finally:
            if not task.done():
                task.cancel()
            try:
                await d.pop.aio(key)
            except Exception:  # noqa: BLE001
                pass

    return await with_keepalive(follow(), ctx, "TextureFlow")


async def _tf_collect(res: dict, call: _TfCall, backend: str, job: Optional[str]) -> dict:
    """The server's render dict → files in the library + the reply + `_provenance` (both backends)."""
    tf_queue.report(job, phase="saving")
    # The main video is the library item; the previews are scratch beside the job.
    # The file is named after the server's request_id (it carries the timestamp), so a
    # file on disk alone leads back to its draft bundle.
    response: dict = {}
    request_id = res.get("request_id")
    scratch = library.intermediates_dir() / (job or f"texture_flow_{project.stamp()}")
    for key, out in res["outputs"].items():
        ext = Path(out["filename"]).suffix or ".mp4"
        if key == "output_video":
            path = library.output_path("texture_flow", ext, name=f"texture_flow_{request_id}" if request_id else "")
        else:
            scratch.mkdir(parents=True, exist_ok=True)
            path = str(scratch / f"{key}{ext}")
        await asyncio.to_thread(Path(path).write_bytes, out["bytes"])
        response[key] = path
    info = res.get("info") or {}
    finish, source = call.finish, call.source
    response.update(seed=res["params"].get("seed"), params=res["params"],
                    request_id=request_id, timings=res["timings"])
    # Spec ≥ 2.2.0: the bundle a later finish_from=<request_id> finishes (servers before it send none).
    stage = info.get("stage") or ("finish" if finish else "draft" if call.args.get("draft") else "full")
    bundle = {k: info["draft"].get(k) for k in ("id", "expires_at")} if isinstance(info.get("draft"), dict) else None
    if bundle:
        response["draft"] = bundle
    for k in ("finished_from", "finish_warnings"):
        if info.get(k):
            response[k] = info[k]
    # Cost = billed container seconds on the endpoint's GPU, all on the main
    # output; a local render costs nothing.
    t = res["timings"]
    seconds = (t.get("total_s") or 0) + ((t.get("restore_s") or 0) if t.get("cold_start") else 0)
    main = response.get("output_video")
    paid = backend == "modal"
    if paid:
        model = f"{_tf_target()[0]} (TextureFlow)"
    else:
        model = f"textureflow-local (TextureFlow, {info.get('gpu') or tf_queue.S.local.gpu or 'desktop GPU'})"
    rec_args = dict(call.sent) if call.recipe else {}
    if source:  # a finish records the draft's settings too (More like this, the Settings list)
        drop = {"draft", "seed", "model", "finish_from"}
        rec_args = {**{k: v for k, v in (source["record"].get("args") or {}).items() if k not in drop}, **call.sent}
    if call.moved:  # the record says where it really rendered, not the backend it was submitted with
        rec_args["backend"] = backend
    # Q7: the stage timings + sizes are the ETA model's training data (tf_eta) and the lab's dataset.
    sizes = {"stage_s": info.get("stage_s"), "gpu": info.get("gpu"), "first_pass_size": info.get("size"),
             "output_size": info.get("final_size"), "n_frames": info.get("n_frames"),
             "n_output_frames": info.get("n_output_frames"), "steps": info.get("steps"), "timings": t}
    response["_provenance"] = {
        "paid": paid,
        "est_usd": {str(Path(main).resolve()): seconds * _TF_USD_PER_S} if main and paid else {},
        "args": {**rec_args, "seed": res["params"].get("seed"), "model": model},
        "record": {"textureflow": {
            "request_id": request_id, "backend": backend, "stage": stage, "draft": bundle,
            "params": res["params"], **({"finished_from": finish} if finish else {}), **sizes,
        }},
        **call.region_info,
    }
    if source:  # lineage: draft → final (the draft's render id, even if its mp4 is gone)
        response["_provenance"]["parent"] = source["id"]
    asked, got = res["params"].get("n_seconds"), info.get("n_frames")
    if asked and got and abs(got / 8 - float(asked)) > 0.01:  # n_frames counts the endpoint's 8 fps frames
        call.warnings.append(
            f"rendered {got / 8:g} s, not the n_seconds={float(asked):g} asked: without a control_input the "
            f"endpoint rounds the length up to whole 4 s loops (at most 1.25x), so only multiples of 4 s are "
            f"exact. A diffusion_mask or control video of {float(asked):g} s restarts mid-clip in this render.")
    if call.warnings:
        response["warnings"] = call.warnings
    return await attach_clip(response, "output_video", call.playable)


async def _texture_flow(
    region: Optional[str] = None,
    allow_over_cap: bool = False,
    playable: bool = True,
    recipe: Optional[str] = None,
    backend: Optional[str] = None,
    ctx: Optional[Context] = None,
    **spec_args: Any,
) -> dict:
    """The body of `texture_flow`; its signature + docstring are generated (`_tf_tool`).

    Checks (args, spend cap) → tracked by `tf_queue` → Modal: wait for a lane slot, spawn; local: hold
    while the desktop is unreachable, submit (the server queues it) → files into the library. A queued
    job the operator moves re-routes here (`tf_queue.Moved` / `acquire_modal` returning "local")."""
    call = _tf_prepare(region=region, playable=playable, recipe=recipe, backend=backend, **spec_args)
    args = call.args
    if call.backend == "local":
        textureflow_local.config()  # unconfigured: a clear error now
        if not tf_queue.ssh_host():
            # Without SSH the hub can't wake the desktop: one that is off fails here (≈ 2 s), before
            # the spend check — even a wait=false caller sees it.
            await textureflow_local.health()
    est = {"modal": _tf_estimate({**args, "backend": "modal"}) if not call.finish else _TF_EST_FINISH_USD,
           "local": 0.0}
    files = await asyncio.to_thread(_tf_pack_media, args)
    job = jobs.current_job.get()
    if job:  # in its lane from here (status "queued"), so a wait=false reply already says so
        await tf_queue.track(job, call.backend, call.eta_args, pinned=bool(call.finish), est=est,
                             allow_over_cap=allow_over_cap, label=call.label)
    try:
        provenance.check_spend(est[call.backend], allow_over_cap)
        backend_now = call.backend
        while True:
            entry = tf_queue.entry(job)
            backend_now = entry.backend if entry else backend_now
            if backend_now == "modal":
                if job and await tf_queue.acquire_modal(job) != "modal":
                    continue  # moved to local while it waited
                try:
                    res = await _tf_modal(args, files, job, ctx)
                finally:
                    tf_queue.release(job or "")
                break
            try:
                if job:
                    await tf_queue.hold_local(job)
                mb = sum(len(b) for b in files.values()) / 1e6
                log_progress("texture_flow", f"Rendering on the local GPU ({len(files)} local file(s), {mb:.1f} MB)...")
                res = await textureflow_local.render(args, files, ctx, job=job,
                                                     meta={"client": "wzrd", "label": call.label})
                tf_queue.release(job or "")
                break
            except tf_queue.Moved:
                tf_queue.consume_move(job or "")
                log_progress("texture_flow", f"job {job} moved to Modal")
        call.moved = backend_now != call.backend
        return await _tf_collect(res, call, backend_now, job)
    finally:
        if job:
            tf_queue.finish(job)


async def adopt_local(row: dict) -> None:
    """Hub start (render-queue Q8): finish a local job a previous hub submitted — follow the server job,
    save its files, record them, end the job row. Runs as a hub task (`tf_queue.adopt_all`)."""
    from . import _log

    job, t0 = row["id"], float(row["started"])
    client_args = library._loads(row["args"], {})
    if "hap" in client_args:  # a job row from before the hap= → playable= rename
        client_args["playable"] = client_args.pop("hap")
    server_id = jobs.remote_parts(row["remote"])[1]  # adopt_all picks only `local|…` rows
    tokens = [(jobs.current_job, jobs.current_job.set(job)),
              (library.current_dest, library.current_dest.set(row.get("dest"))),
              (project.call_project, project.call_project.set(row.get("project") or project.NO_SHOW_PIN))]
    try:
        try:
            call = _tf_prepare(**{k: v for k, v in client_args.items() if k != "allow_over_cap"})
        except Exception:  # noqa: BLE001 — a recipe gone since: keep what the job row has
            call = _TfCall(dict(client_args), dict(client_args), "local", client_args.get("finish_from"),
                           None, None, {}, [], client_args.get("playable", True))
        call.backend = "local"
        await tf_queue.track(job, "local", call.eta_args, pinned=True, est={"local": 0.0}, label=call.label)
        e = tf_queue.entry(job)
        if e:
            e.server_id, e.local = server_id, "queued"
        await tf_queue.hold_local(job)
        res = await textureflow_local.collect(server_id, None, job)
        tf_queue.release(job)
        result = await _tf_collect(res, call, "local", job)
        result, records, cost = await asyncio.to_thread(_log._with_provenance, "texture_flow", client_args,
                                                        result, t0, job)
        jobs.finish(job, ok=True, outputs=[r["path"] for r in records], est_usd=cost)
        log_progress("texture_flow", f"re-adopted job {job} finished: {result.get('output_video')}")
    except asyncio.CancelledError:
        jobs.finish(job, ok=False, error="cancelled", cancelled=True)
        raise
    except Exception as exc:  # noqa: BLE001
        jobs.finish(job, ok=False, error=str(exc))
        log_progress("texture_flow", f"re-adopted job {job} failed: {exc}")
    finally:
        tf_queue.finish(job)
        jobs.forget(job)
        for var, token in reversed(tokens):
            var.reset(token)


def _tf_tool():
    """`texture_flow` = `_texture_flow` with the spec's args as its parameters and docs (`tf_spec`)."""
    import inspect

    spec = tf_spec.current().spec
    own = list(inspect.signature(_texture_flow, eval_str=True).parameters.values())[:-1]  # minus **spec_args
    skip = {p.name for p in own}
    params = tf_spec.parameters(spec, skip) + own

    async def texture_flow(**kwargs):
        return await _texture_flow(**kwargs)

    texture_flow.__signature__ = inspect.Signature(params, return_annotation=dict)
    texture_flow.__annotations__ = {**{p.name: p.annotation for p in params}, "return": dict}
    finish = "finish_from" in spec["parameters"]
    notes = {**_TF_NOTES, **(_TF_FINISH_NOTES if finish else {})}
    intro = _TF_INTRO + ("\n\n" + _TF_FINISH_INTRO if finish else "")
    lines = tf_spec.args_doc(spec, notes, skip) + [f"{k}: {v}" for k, v in _TF_OWN_DOCS.items()]
    texture_flow.__doc__ = (spec["summary"].strip() + "\n\n" + intro + "\n\nArgs:\n"
                            + "\n".join(f"    {line}" for line in lines))
    return tool(title="TextureFlow animation", tags={"generate", "textureflow"}, open_world=True,
                render=True)(texture_flow)


texture_flow = _tf_tool()


# ---------------------------------------------------------------------------
# Pack — the offline ↔ realtime handoff
# ---------------------------------------------------------------------------
_PACK_TAGS_SCHEMA = {
    "type": "object",
    "properties": {
        "regions": {
            "type": "object",
            "description": "Per-mask metadata keyed by mask id (or filename).",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "Group ids this region joins."},
                    "parent": {"type": "string"},
                    "z": {"type": "integer"},
                },
            },
        },
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "members": {"type": "array", "items": {"type": "string"}}},
                "required": ["id", "members"],
            },
        },
    },
}


@tool(title="Build pack", tags={"regions", "engine"}, project_arg=True, app_only=True)
async def build_pack(
    masks: list[str],
    surface_image: Optional[str] = None,
    mask_ids: Optional[list[str]] = None,
    tags: Annotated[
        Optional[dict[str, Any]],
        Field(description="Optional per-region labels/tags/parent/z and groups (a tag is a group of that id).",
              json_schema_extra=_PACK_TAGS_SCHEMA),
    ] = None,
    projector_width: int = 0,
    projector_height: int = 0,
    source_capture: Optional[str] = None,
    canny: Optional[str] = None,
    feather_px: int = 1,
    include_background: bool = False,
    pack_name: Optional[str] = None,
    surface_lit_image: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """Build a pack (pack.json + masks/ + references/) in the project's packs/ — what the realtime engine loads.

    Each mask becomes one addressable region. Give stable `mask_ids` so the
    scene's layers keep targeting the same region across re-shoots/re-segmentations.
    Masks straight from extract_color_regions carry their region's padded
    `source_box` into the pack (where the engine places that region's clips).
    The groups of the show's current pack come along (in the new pack's
    identity.json, members it no longer has dropped), unless `tags` defines
    that group itself; labels don't.
    If the project has no scene.json yet, a starter one pointing at this pack
    is written; an existing one is repointed at it, and a layer targeting a
    region or group the pack doesn't have moves to the whole wall (`note` names them). In a project with a canvas the pack is authored at the canvas (the engine
    scales it to the projector): leave projector_width/height unset, and the
    surface_image must be canvas-sized. No masks: one region, `wall`, covering the
    whole canvas (a show with no segmentation map).

    Args:
        masks: Mask images (paths/URLs), typically extract_color_regions' region_mask files. Max 256. Empty: one whole-canvas region.
        surface_image: The darkened/aligned surface (preview overlay; sets projector resolution if not given).
        mask_ids: Semantic ids parallel to `masks` (same length); default = mask file stems.
        projector_width: Projects without a canvas only: pixels; defaults to the surface image width.
        projector_height: Projects without a canvas only: pixels; defaults to the surface image height.
        source_capture: Original photo, copied into references/.
        canny: Edge aid image, copied into references/.
        feather_px: Mask edge feathering radius (0 = hard edges).
        include_background: Also generate `000_background.png`, the complement of all masks.
        pack_name: Folder name under packs/; default timestamped.
        surface_lit_image: The bright crop surface_image was darkened from (the operator's lit preview view).
    """
    from wzrd.pack import build_pack as _build, islands_source_boxes

    if mask_ids and len(mask_ids) != len(masks):
        raise ToolError("mask_ids length must match masks length")
    size = _canvas(projector_width=projector_width, projector_height=projector_height)

    resolved_masks = await asyncio.gather(*(resolve_input_async(m, suffix=".png") for m in masks))

    async def _opt(ref: Optional[str]) -> Optional[str]:
        return await resolve_input_async(ref, suffix=".png") if ref else None

    surf_path, src_path, cny_path, lit_path = await asyncio.gather(
        _opt(surface_image), _opt(source_capture), _opt(canny), _opt(surface_lit_image)
    )
    if size and surf_path:
        _check_canvas_image(surf_path, size, "surface_image")
    if size and lit_path:
        _check_canvas_image(lit_path, size, "surface_lit_image")
    if not resolved_masks:
        resolved_masks, mask_ids = [_whole_canvas_mask(size, surf_path)], [WHOLE_CANVAS_REGION]

    # Stage masks with stable, ordered filenames so the pack's mask discovery sees
    # them in the caller's order.
    masks_dir = Path(mkdtemp(prefix="wzrd_masks_")) / "masks_in"
    masks_dir.mkdir()
    ordered: list[str] = []
    for i, src in enumerate(resolved_masks):
        dest = f"{i:03d}_{mask_ids[i] if mask_ids else f'layer_{i:03d}'}.png"  # old word kept: it becomes the region id
        copyfile(src, masks_dir / dest)
        ordered.append(dest)

    # Rekey caller per-mask metadata to the staging filenames so it applies.
    rekeyed = dict(tags or {})
    old_spelling = rekeyed.pop("layers", None)
    src_regions = rekeyed.get("regions") or old_spelling or {}
    rekeyed["regions"] = src_regions
    if mask_ids:
        rekeyed["regions"] = {
            ordered[i]: {**src_regions.get(stem, {}), "id": src_regions.get(stem, {}).get("id", stem)}
            for i, stem in enumerate(mask_ids)
        }

    # C4: each mask's padded region box, from the islands.json beside it
    # (staging drops the folder, so look it up here). Caller tags win.
    per_mask = dict(rekeyed["regions"])
    boxes: dict[Path, dict[str, list[int]]] = {}
    for i, src in enumerate(resolved_masks):
        folder = Path(src).parent
        if folder not in boxes:
            boxes[folder] = islands_source_boxes(folder)
        box = boxes[folder].get(Path(src).name)
        if box and "source_box" not in per_mask.get(ordered[i], {}):
            per_mask[ordered[i]] = {**per_mask.get(ordered[i], {}), "source_box": box}
    rekeyed["regions"] = per_mask

    projector_resolution = size or (
        (projector_width, projector_height) if projector_width > 0 and projector_height > 0 else None
    )

    prior_groups = await asyncio.to_thread(provenance.groups)  # before this pack can become the newest
    # The pack lands in the project so render-core loads it straight off disk.
    pack_dir = Path(project.output_dir("build_pack", kind=project.PACKS, name=pack_name or ""))
    log_progress("build_pack", "Building pack...")
    pack = await asyncio.to_thread(
        _build,
        masks_dir=str(masks_dir), output_dir=str(pack_dir), surface=surf_path, tags=rekeyed,
        projector_resolution=projector_resolution, source_capture=src_path, canny=cny_path,
        feather_px=feather_px, include_background=include_background, mask_frame=size,
        surface_lit=lit_path, **_crop_depth(lit_path),
    )
    _carry_groups(pack_dir, pack, prior_groups)
    maps = await asyncio.to_thread(_refresh_maps, pack_dir)
    scene_json, created = _starter_scene(pack_dir)
    moved = [] if created else _repoint_scene(pack_dir, pack)
    result = {
        "scene": pack,
        "pack_dir": str(pack_dir),
        "pack_json": str(pack_dir / "pack.json"),
        "region_count": pack["region_count"],
        "projector_resolution": pack["projector_resolution"],
        "scene_json": scene_json,
        "scene_json_created": created,
        **maps,
    }
    if moved:
        result["note"] = f"layers {', '.join(moved)} targeted regions this pack doesn't have: they now cover the whole wall. Retarget them to the new regions."
    return result


def _refresh_maps(pack_dir: Path) -> dict:
    """The show's conditioning maps (`wzrd.conditioning`) remade from *pack_dir*:
    `{conditioning: folder}`, or `{conditioning_error}` (never fails the caller;
    the files go unrecorded on purpose, they are remade with every pack)."""
    from wzrd import conditioning

    out = project.project_dir() / conditioning.FOLDER
    try:
        conditioning.refresh(pack_dir, out)
    except Exception as exc:  # a side product: the pack/depth it rides on stays good
        log_progress("conditioning", f"maps not made: {exc}")
        return {"conditioning_error": str(exc)}
    return {"conditioning": str(out)}


def _crop_depth(lit_path: Optional[str]) -> dict:
    """`build_pack`'s `depth` + `relief` for this crop: the maps show setup made of
    it (beside `<run>_lit.png`: the tuned pair, or for a crop from before depth
    tuning the model's own map), if they have landed yet. `estimate_depth` adds
    them to the pack later otherwise."""
    if not lit_path:
        return {}
    from wzrd.depth import depth_path_for
    from wzrd.depth_tune import outputs_for

    base = depth_path_for(lit_path)
    tuned = outputs_for(base)
    if tuned["depth"].is_file():
        return {"depth": str(tuned["depth"]), "relief": str(tuned["relief"]) if tuned["relief"].is_file() else None}
    return {"depth": str(base)} if base.is_file() else {}


async def _apply_tuning(base: Path, dials: Optional[dict], show: str) -> dict:
    """Tune the model's map *base* (`wzrd.depth_tune`: saved dials when *dials* is
    None) and make the result the show's depth: pinned as `depth` + `relief` (the
    model's map as `depth_model`), copied into every pack built from that crop, the
    conditioning maps remade when the scene plays one of them."""
    from wzrd import depth_tune
    from wzrd.pack import attach_depth, packs_from_crop

    from . import assets

    res = await asyncio.to_thread(depth_tune.apply, project.project_dir(), base, dials)
    for name, path in (("depth_model", str(base)), ("depth", res["depth"]), ("relief", res["relief"])):
        await asyncio.to_thread(assets.pin, name, path, by="app", name=show)
    crop = base.with_name(base.name.replace("_depth.png", "_lit.png"))
    packs = await asyncio.to_thread(packs_from_crop, project.kind_dir(project.PACKS), crop) if crop.is_file() else []
    for p in packs:
        await asyncio.to_thread(attach_depth, p, res["depth"], None, res["relief"])
    current = await asyncio.to_thread(_scene_pack)
    plays = current is not None and current.resolve() in {p.resolve() for p in packs}
    maps = await asyncio.to_thread(_refresh_maps, current) if plays else {}
    return {**res, **maps, "packs": [str(p) for p in packs]}


@tool(title="Tune depth map", tags={"surface"}, idempotent=True, app_only=True, project_arg=True)
async def tune_depth(
    near: Optional[float] = None,
    far: Optional[float] = None,
    flatten: float = 1.0,
    detail: float = 0.03,
    smooth: float = 0.3,
    ctx: Optional[Context] = None,
) -> dict:
    """Show setup's depth dials, saved: remake the show's depth and relief maps from the depth model's map of its locked crop (wzrd/depth_tune.py; the model isn't run again). Writes `<run>_depth_tuned.png` + `<run>_relief.png` beside it, the dials to `depth_tuning.json`, pins `depth` + `relief`, and copies both into every pack built from that crop.

    Args:
        near: Nearer than this (offset from the wall's plane, the model map's units) is foreground: flattened into the wall. None = no cut.
        far: Farther than this is background: no surface. None = no cut.
        flatten: 0-1, how much of the wall's overall tilt is taken out of the depth map.
        detail: The size that splits relief from the rest, as a fraction of the canvas height.
        smooth: 0-1, edge-preserving smoothing of the model's noise.
    """
    from wzrd import depth_tune

    base = await asyncio.to_thread(depth_tune.show_base, project.project_dir())
    if base is None:
        raise ToolError("this show has no depth map yet: lock in a crop in the Surface step first")
    dials = {"near": near, "far": far, "flatten": flatten, "detail": detail, "smooth": smooth}
    return {**await _apply_tuning(base, dials, project.active_project()), "show": project.active_project()}


@tool(title="Depth map", tags={"surface"}, idempotent=True, render=True, app_only=True, project_arg=True)
async def estimate_depth(image: str, out: Optional[str] = None, ctx: Optional[Context] = None) -> dict:
    """The surface's depth map (Depth Pro 2 L, wzrd/depth.py): a 16-bit grey PNG at the crop's size, inverse depth with near = bright, 0 = no surface (sky, voids), normalised per show. Show setup starts it in the background when a crop is locked in.

    It reads the run's shape photo (`<run>_shape.png`, `wzrd.conditioning.shape_photo`), else its aligned ambient photo (`<run>_ambient.png`) when there is one (the room lit is a fairer picture of the shapes than the projector's white), else the crop. The model's map is then tuned with the show's depth dials (`tune_depth`; a new crop starts with its range open): the tuned depth map and the relief map are pinned as the show's `depth` + `relief` assets (the model's own as `depth_model`) and copied into every pack built from this crop (`<pack>/depth.png` + `relief.png`), where the engine reads them as `surface_depth` / `surface_relief` from its next plan build. A crop that is no longer the show's when the model finishes pins nothing. First run per machine: minutes (packages + ~1.4 GB of weights); then ~8 s on an M2.

    Args:
        image: The locked crop (`<run>_lit.png`).
        out: Exact output path (.png). Default: `<run>_depth.png` beside the crop.
    """
    from wzrd import depth as wdepth
    from wzrd.conditioning import shape_photo

    from . import assets

    ok, why = wdepth.available()
    if not ok:
        raise ToolError(why)
    crop = await resolve_input_async(image, suffix=".png")
    dest = Path(out) if out else wdepth.depth_path_for(crop)
    if job := jobs.current_job.get():
        jobs.update(job, dest=str(dest.parent))
    jobs.submitted()
    ambient = Path(crop).with_name(wdepth.depth_path_for(crop).name.replace("_depth.png", "_ambient.png"))
    source = shape_photo(crop) or (str(ambient) if ambient.is_file() else crop)
    log_progress("estimate_depth", f"depth model on {Path(source).name}")
    res = await asyncio.to_thread(wdepth.estimate_depth, source, dest)
    show = project.active_project()
    # A crop locked in after this one started is the show's surface now: its own
    # depth job pins; this map would not line up.
    lit = (await asyncio.to_thread(assets.list_assets, show)).get("surface_lit") or {}
    if lit.get("path") and Path(lit["path"]).resolve() != Path(crop).resolve():
        return {**res, "source": source, "show": show, "packs": [], "superseded": True,
                "_provenance": {"parent": {str(dest): source}}}
    tuned = await _apply_tuning(Path(dest), None, show)
    return {**res, **tuned, "model": str(dest), "source": source, "show": show,
            "_provenance": {"parent": {str(dest): source}}}


def _scene_pack() -> Optional[Path]:
    """The pack the show's scene.json plays (its conditioning maps come from it)."""
    from wzrd.pack import scene_pack

    root = project.project_dir()
    try:
        return scene_pack(root)
    except (OSError, ValueError):
        return None


def _carry_groups(pack_dir: Path, pack: dict, prior: list[dict]) -> None:
    """Keep the show's groups across a rebuild: each pack is a fresh folder and
    groups live in its identity.json. A group the new manifest defines wins."""
    import json

    ids = {region["id"] for region in pack_regions(pack)}
    defined = {g["id"] for g in pack.get("groups", [])}
    carried = {g["id"]: kept for g in prior if g["id"] not in defined
               if (kept := [m for m in g["members"] if m in ids])}
    if carried:
        identity = {"version": provenance.IDENTITY_VERSION, "groups": carried, "labels": {}}
        (pack_dir / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")


def _repoint_scene(pack_dir: Path, pack: dict) -> list[str]:
    """Point the project's scene (and its unpromoted design draft) at *pack_dir*.

    The new pack is the wall now: a layer whose region or group it lacks (the
    engine would refuse it) moves to the whole wall, as a deck import does.
    Returns those layers' ids. Never leaving the scene on the old pack matters:
    the conditioning maps are remade for the new one, and the engine reads them
    all as absent while it plays another.
    """
    import json

    from wzrd.utils import write_text_atomic

    from .deck_import import _WHOLE

    root = project.project_dir()
    ids = {region["id"] for region in pack_regions(pack)}
    groups = {g["id"] for g in provenance.merged_groups(pack, provenance._identity(pack_dir))}
    rel = pack_dir.relative_to(root).as_posix()
    moved: list[str] = []
    for path in (root / "scene.json", root / ".wzrd" / "design.scene.json"):
        if not path.is_file():
            continue
        doc = normalize_scene(json.loads(path.read_text()))
        for layer in doc.get("layers", []):
            select = layer.get("select") or {}
            if any(key in select and select[key] not in known for key, known in (("region", ids), ("group", groups))):
                layer["select"] = dict(_WHOLE)
                if layer.get("id") not in moved:
                    moved.append(layer.get("id"))
        doc["pack"] = rel
        write_text_atomic(path, json.dumps(doc, indent=2) + "\n", path.with_suffix(".tmp"))
    return moved


def _starter_scene(pack_dir: Path) -> tuple[str, bool]:
    """Write `<project>/scene.json` pointing at *pack_dir* unless one exists.

    The engine refuses to boot without a scene + pack and nothing else writes
    a scene offline, so without this a fresh project can't be opened.
    """
    import json

    path = project.project_dir() / "scene.json"
    starter = {
        "version": 1,
        "pack": pack_dir.relative_to(project.project_dir()).as_posix(),
        "transport": {"bpm": 120},
        "layers": [],
        "post": [],
    }
    try:
        with open(path, "x") as f:  # "x": never overwrite, even in a race
            json.dump(starter, f, indent=2)
            f.write("\n")
    except FileExistsError:
        return str(path), False
    return str(path), True

