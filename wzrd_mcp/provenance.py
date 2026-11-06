"""Render records, the daily spend cap, and `region=` lookup.

Studio contract L2 (replacing the gig's C2 `.meta.json` sidecars): every media
file a tool call creates gets a **render id** and a creation record, embedded
in the file itself as the `wzrd` tag (`identity.write_tag`) and stored as a
`renders` + `files` row in `library.db`. Labels live in the database, keyed by
the id, so renaming or moving the file never loses them.

Tools never write records themselves. `logged_tool` calls `record_outputs`
after every successful call: outputs are the media paths in the result that
the call created (anywhere — the library, a project, beside a source). A tool
that knows more returns a private `_provenance` dict, popped before the result
reaches the agent:

    {"est_usd": {path: usd}, "args": {...}, "region": target, "source_box": [...],
     "parent": path | render id | {output path: path}, "variant_of": {clip path: source path},
     "paid": bool, "record": {extra top-level record fields}, "reused": [existing files in the result, never tagged]}

`record` adds tool-specific fields to every master record of the call
(e.g. `rectify_surface`'s `corners` / `manual_corners`); the standard keys
always win.

`est_usd` is keyed per output so a multi-output call is counted once, on the
file that cost the money. `variant_of` marks a playable clip made from a source in the
same call (or by `make_playable`): it shares the source's render id (S8).

Old sidecars are still read (`legacy_sidecar`) wherever a record is looked
up, and absorbed into the database when their folder is indexed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastmcp.exceptions import ToolError

from . import identity, jobs, library, project
from .compat import pack_regions

SIDECAR_SUFFIX = ".meta.json"  # legacy (gig C2), read-only now
THUMB_SUFFIX = ".thumb.jpg"  # legacy clip preview beside a .mov (gig C3), read-only now
RECORD_SCHEMA = identity.TAG_SCHEMA
_NO_RECORD = {"save_recipe"}  # writes into library/recipes — not renders


# ---------------------------------------------------------------------------
# Records (L2)
# ---------------------------------------------------------------------------
def sidecar_path(path: str | Path) -> Path:
    return Path(f"{path}{SIDECAR_SUFFIX}")


def legacy_sidecar(path: str | Path) -> Optional[dict]:
    try:
        return json.loads(sidecar_path(Path(path).resolve()).read_text())
    except (OSError, ValueError):
        return None


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def _inputs(client_args: dict) -> list[str]:
    """Local files (resolved) and URLs among the call's arguments, in order."""
    seen: list[str] = []
    for s in _strings(client_args):
        if s.startswith(("http://", "https://")):
            ref = s
        else:
            if not (s.startswith(("/", "~")) or os.sep in s):
                continue
            try:  # a prompt with a "/" in it reads as a path; a long stretch of it raises ENAMETOOLONG
                p = Path(s).expanduser()
                if not p.is_file():
                    continue
            except (OSError, ValueError):
                continue
            ref = str(p.resolve())
        if ref not in seen:
            seen.append(ref)
    return seen


def _outputs(result: dict, since: float, inputs: list[str]) -> list[str]:
    """Media files in *result* that this call wrote (not inputs, not scratch)."""
    scratch = library.wzrd_dir()
    found: list[str] = []
    for s in _strings(result):
        if not s.startswith("/") or s.endswith((SIDECAR_SUFFIX, THUMB_SUFFIX)):
            continue
        p = Path(s)
        if identity.media_kind(p) is None or not p.is_file():
            continue
        p = p.resolve()
        if str(p) in inputs or str(p) in found or p.is_relative_to(scratch):
            continue
        if p.stat().st_mtime < since - 2:
            continue
        found.append(str(p))
    return found


def _input_ref(ref: str) -> dict:
    if ref.startswith(("http://", "https://")):
        return {"name": ref, "fp": None}
    try:
        fp = identity.fingerprint(ref)
    except OSError:
        fp = None
    return {"name": Path(ref).name, "path": ref, "fp": fp}


def _render_id_of(path: str) -> Optional[str]:
    try:
        return library.resolve_id(path)
    except Exception:  # noqa: BLE001
        return None


def _parent_id(parent: Optional[str]) -> Optional[str]:
    """A parent given as a render id (`r_…`, e.g. a finished draft whose mp4 may be gone) or a file path."""
    if not parent:
        return None
    if parent.startswith("r_") and library.query_one("SELECT 1 FROM renders WHERE id=?", (parent,)):
        return parent
    return _render_id_of(parent) if Path(parent).is_file() else None


def record_outputs(tool: str, client_args: dict, result: dict, since: float,
                   prov: Optional[dict] = None, job: Optional[str] = None) -> list[dict]:
    """Tag + record every output of one tool call. Returns `[{path, id}]`."""
    if tool in _NO_RECORD:
        return []
    prov = prov or {}
    # `out` names the file this call just wrote: it exists now, but it's no input.
    inputs = _inputs({k: v for k, v in client_args.items() if k != "out"})
    # `reused` has to be said: `_outputs` goes by age, and a file written seconds ago looks like this call's.
    outputs = [o for o in _outputs(result, since, inputs) if o not in (prov.get("reused") or ())]
    if not outputs:
        return []
    est = prov.get("est_usd") or {}
    variant_of = {str(Path(k).resolve()): str(Path(v).resolve()) for k, v in (prov.get("variant_of") or {}).items()}
    local_inputs = [i for i in inputs if i.startswith("/")]
    default_parent = local_inputs[0] if local_inputs else None
    parents = prov.get("parent", default_parent)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    duration = round(time.time() - since, 2)
    canvas = project.canvas()
    show = project.active_show()
    shown = {"project": show} if show else {}  # a generator with no show open: no `project` at all
    input_refs = [_input_ref(i) for i in inputs]
    args = {k: v for k, v in {**client_args, **(prov.get("args") or {})}.items() if v is not None}
    ids: dict[str, str] = {}
    done = []
    # Masters first, so a HAP made in the same call finds its source's id.
    for out in sorted(outputs, key=lambda o: o in variant_of):
        if out in variant_of:
            src = variant_of[out]
            rid = ids.get(src) or _render_id_of(src) or f"fp_{identity.fingerprint(src)}"
            master = library.render(rid)["record"] if library.query_one(
                "SELECT 1 FROM renders WHERE id=?", (rid,)) else {}
            if master and prov.get("region") and not master.get("region"):
                # make_playable(region=) files a source that records none (a stitched story).
                master = {**master, "region": prov["region"], "source_box": prov.get("source_box")}
                with library.tx() as c:
                    c.execute("UPDATE renders SET region=?, record=? WHERE id=?",
                              (prov["region"], library._dumps(master), rid))
            if not master and prov.get("region"):
                with library.tx() as c:
                    c.execute("UPDATE renders SET region=? WHERE id=? AND region IS NULL", (prov["region"], rid))
            record = {**master, "id": rid, "variant": library.PLAYABLE} if master else {
                "schema": RECORD_SCHEMA, "id": rid, "variant": library.PLAYABLE, "tool": tool, "args": args,
                "inputs": [_input_ref(src)], "parent": None, "created": created, "est_usd": 0.0,
                "duration_s": duration, "job": job, **shown, "canvas": None,
                "region": prov.get("region"), "source_box": prov.get("source_box"),
            }
        else:
            parent = parents.get(out, default_parent) if isinstance(parents, dict) else parents
            record = {
                **(prov.get("record") or {}),
                "schema": RECORD_SCHEMA, "id": identity.new_id(), "variant": "master", "tool": tool,
                "args": args, "inputs": input_refs,
                "parent": _parent_id(parent),
                "created": created, "est_usd": round(float(est.get(out, 0.0)), 4),
                "duration_s": duration, "job": job, **shown,
                "canvas": list(canvas) if canvas else None,
                "region": prov.get("region"), "source_box": prov.get("source_box"),
            }
        try:
            identity.write_tag(out, record)
        except Exception as exc:  # noqa: BLE001 — the database row still identifies it (by fp)
            from ._log import log_progress

            log_progress(tool, f"wzrd tag not embedded in {out}: {exc}")
        library.index_file(out, record=record)
        ids[out] = record["id"]
        done.append({"path": out, "id": record["id"]})
    return done


# ---------------------------------------------------------------------------
# Spend cap (S15): daily, global, summed from the jobs table — see jobs.py
# ---------------------------------------------------------------------------
def check_spend(est_usd: float, allow_over_cap: bool) -> None:
    jobs.check_spend(est_usd, allow_over_cap)


def spend_report() -> dict:
    return jobs.spend_report()


# ---------------------------------------------------------------------------
# region= : a target (a region id, or group:<group id>) -> its placement box
# ---------------------------------------------------------------------------
GROUP_PREFIX = "group:"  # region ids can't contain ":", so the two never clash
IDENTITY_VERSION = 1  # render-core's IDENTITY_VERSION: the engine owns <pack>/identity.json


def _pack_json(name: Optional[str] = None) -> Path:
    root = project.project_dir(name)
    scene = root / "scene.json"
    if scene.is_file():
        try:
            pack = json.loads(scene.read_text()).get("pack")
        except ValueError:
            pack = None
        if pack:
            path = (root / pack / "pack.json").resolve()
            if path.is_file():
                return path
    packs = sorted((root / project.PACKS).glob("*/pack.json"), key=lambda p: p.stat().st_mtime)
    if not packs:
        raise ToolError(
            f"region=: project {name or project.active_project()!r} has no pack yet — "
            f"the operator builds it in the app's Show setup (Regions step)"
        )
    return packs[-1]


def _identity(pack_dir: Path) -> dict:
    """The engine-written sidecar: the operator's groups + labels, over the manifest."""
    try:
        return json.loads((pack_dir / "identity.json").read_text())
    except (OSError, ValueError):
        return {}


def _placement_box(region: dict) -> Optional[list[int]]:
    """The region's padded `source_box` (C4) when valid, else its `bbox`: the same
    fallback the engine uses to place a clip in that region."""
    box = region.get("source_box")
    return box if box and box[2] > box[0] and box[3] > box[1] else region.get("bbox")


def group_box(union: list[int]) -> list[int]:
    """A group's box: *union* padded to the closest Nano Banana native aspect, so
    a render at that size fills it. render-core implements this same rule; the
    two must agree (the same test vectors in `test.py` groups and `pack.rs`).
    """
    from wzrd.utils import NANO_BANANA_SIZES

    x0, y0, x1, y1 = union
    w, h = x1 - x0, y1 - y0
    best = None
    for aw, ah in NANO_BANANA_SIZES.values():
        if w / h >= aw / ah:
            nw, nh = w, math.ceil(w * ah / aw)
        else:
            nw, nh = math.ceil(h * aw / ah), h
        padding = nw * nh - w * h
        if best is None or padding < best[0]:
            best = (padding, nw, nh)
    _, nw, nh = best
    left, top = x0 - (nw - w) // 2, y0 - (nh - h) // 2
    return [left, top, left + nw, top + nh]


def merged_groups(manifest: dict, identity: dict) -> list[dict]:
    """The pack's groups as the engine sees them: `[{id, members, source_box}]`.

    Manifest groups, with an old pack's region `tags` folded in (tag `x` = group
    `x`, unioned with a manifest group of that id); then the identity sidecar
    replaces by id, `[]` being a tombstone. Unknown members drop, and a group
    left with none doesn't exist.
    """
    regions_by_id = {region.get("id"): region for region in pack_regions(manifest)}
    members: dict[str, list[str]] = {}
    for group in manifest.get("groups") or []:
        members.setdefault(group["id"], []).extend(group.get("members") or [])
    for region_id, region in regions_by_id.items():
        for tag in region.get("tags") or []:
            members.setdefault(tag, []).append(region_id)
    for group_id, ids in (identity.get("groups") or {}).items():
        members[group_id] = list(ids)
    out = []
    for group_id, ids in members.items():
        known = [m for m in dict.fromkeys(ids) if m in regions_by_id]
        if not known:
            continue
        boxes = [box for box in (_placement_box(regions_by_id[m]) for m in known) if box]
        union = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                 max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None
        out.append({"id": group_id, "members": known, "source_box": group_box(union) if union else None})
    return out


def groups(name: Optional[str] = None) -> list[dict]:
    """Every group of the show's pack, each with its box. Empty without a pack."""
    try:
        pack = _pack_json(name)
    except ToolError:
        return []
    return merged_groups(json.loads(pack.read_text()), _identity(pack.parent))


def _target(target: str, pack: Path, manifest: dict) -> tuple[list[dict], Optional[list[int]]]:
    """A `region=` target -> (the regions it covers, its placement box). Refuses an unknown one."""
    all_regions = pack_regions(manifest)
    known_groups = merged_groups(manifest, _identity(pack.parent))
    group_list = ", ".join(f"{GROUP_PREFIX}{g['id']}" for g in known_groups) or "none"
    if target.startswith(GROUP_PREFIX):
        group = next((g for g in known_groups if g["id"] == target[len(GROUP_PREFIX):]), None)
        if group is None:
            raise ToolError(f"region={target!r} is not a group of {pack.parent.name} (groups: {group_list})")
        return [r for m in group["members"] for r in all_regions if r.get("id") == m], group["source_box"]
    region = next((r for r in all_regions if r.get("id") == target), None)
    if region is None:
        ids = ", ".join(sorted(str(r.get("id")) for r in all_regions))
        raise ToolError(f"region={target!r} is not a region of {pack.parent.name} (regions: {ids}; groups: {group_list})")
    return [region], _placement_box(region)


def region_meta(target: str) -> dict:
    """`{"region": target, "source_box": [x0, y0, x1, y1]}` for a region id
    or `group:<group id>`, as a render's record stores them."""
    pack = _pack_json()
    _, box = _target(target, pack, json.loads(pack.read_text()))
    return {"region": target, "source_box": box}


def regions(name: Optional[str] = None) -> list[dict]:
    """Every region of the show's pack: id, label and the box its clips are
    placed in. Empty without a pack."""
    try:
        pack = _pack_json(name)
    except ToolError:
        return []
    labels = _identity(pack.parent).get("labels") or {}
    return [{"id": region.get("id"), "label": labels.get(region.get("id")) or region.get("label"),
             "source_box": _placement_box(region)}
            for region in pack_regions(json.loads(pack.read_text()))]


# Shape images for a region's render, best first: the named assets (canvas-sized
# by contract), then the pack's own surface.
REGION_SHAPE_ASSETS = ("surface_lit", "surface")


def _target_stem(target: str) -> str:
    """File-name part for a target. A group id is free text (it may hold spaces,
    `/` or `:`), so it gets cleaned plus a hash to keep two ids from colliding."""
    if not target.startswith(GROUP_PREFIX):
        return target
    group_id = target[len(GROUP_PREFIX):]
    safe = re.sub(r"[^a-zA-Z0-9_\-]+", "_", group_id)
    return f"group_{safe}_{hashlib.sha1(group_id.encode()).hexdigest()[:6]}"


def region_inputs(target: str, name: Optional[str] = None) -> dict:
    """A target's TextureFlow inputs, cut to its placement box.

    `mask` = the region's mask (white = the region; a group: the union of its
    members' masks), `shape` = the show's surface (`surface_lit`, else
    `surface`, else the pack's surface image) blacked out outside it, both
    cropped to the padded `source_box` — the box the engine fits the clip into,
    so a render at that aspect lands back on the target exactly. Outside the
    canvas the crop is black.

    Why black outside: TextureFlow keeps the shape input wherever the mask is
    black, so an unmasked surface would end up baked into the video around
    the region (the engine hides it at playback; the file shouldn't carry it).
    Cached in `<show>/regions/auto/`, re-cut when the pack or the source
    image is newer (for a group also its members, via `identity.json`).
    """
    from PIL import Image, ImageChops

    from . import assets

    pack = _pack_json(name)
    manifest = json.loads(pack.read_text())
    members, box = _target(target, pack, manifest)
    canvas = manifest.get("projector_resolution")
    if not box or not canvas:
        raise ToolError(f"region={target!r}: the pack has no box or canvas size for it")

    shape_src, shape_from = None, None
    for key in REGION_SHAPE_ASSETS:
        try:
            shape_src, shape_from = assets.resolve(key, name or project.active_project()), key
            break
        except ValueError:
            continue
    if shape_src is None and manifest.get("surface") and (pack.parent / manifest["surface"]).is_file():
        shape_src, shape_from = str(pack.parent / manifest["surface"]), "pack surface"

    out_dir = project.project_dir(name) / project.REGIONS / "auto"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{pack.parent.name}_{_target_stem(target)}"

    def crop(src: Path, mode: str) -> Image.Image:
        with Image.open(src) as im:
            im = im.convert(mode)
            sx, sy = im.width / canvas[0], im.height / canvas[1]
            x0, y0, x1, y1 = box
            return im.crop((round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)))

    mask_srcs = [pack.parent / region["mask"] for region in members]
    deps = [pack, *mask_srcs]
    if target.startswith(GROUP_PREFIX) and (pack.parent / "identity.json").is_file():
        deps.append(pack.parent / "identity.json")

    def stale(dest: Path, *srcs: Path) -> bool:
        return not dest.is_file() or dest.stat().st_mtime < max(p.stat().st_mtime for p in (*deps, *srcs))

    mask_out = out_dir / f"{stem}_mask.png"
    if stale(mask_out):
        union = crop(mask_srcs[0], "L")
        for src in mask_srcs[1:]:
            union = ImageChops.lighter(union, crop(src, "L"))
        union.save(mask_out)
    shape_out = None
    if shape_src:
        shape_out = out_dir / f"{stem}_surface.png"
        if stale(shape_out, Path(shape_src)):
            surface = crop(Path(shape_src), "RGB")
            mask = Image.open(mask_out).convert("L").resize(surface.size)
            Image.composite(surface, Image.new("RGB", surface.size), mask).save(shape_out)

    return {
        "region": target,
        "source_box": box,
        "mask": str(mask_out),
        "shape": str(shape_out) if shape_out else None,
        "shape_from": shape_from,
    }
