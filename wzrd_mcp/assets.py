"""Named project assets — `<project>/assets.json` (show-setup contract A1, G2/G3).

A show names its key files once — the lit photo, the rectified lit crop, the
dark surface, the segmentation map — and every tool takes them as
`asset:<name>` (expanded by `logged_tool` before the body runs, so records
and bodies see real paths). The UI shows the same names in its pickers.

    {"schema": 1, "assets": {
      "surface": {"path": "/abs/file.png", "id": "r_…", "fp": "<size>-<sha1>",
                  "kind": "image", "note": "", "pinned": "2026-10-16T14:30:12",
                  "by": "app"}}}

One name -> one file. Written only by the hub (`/api/project/assets`, the
app's pins), temp + rename under a lock. Pinning indexes the file, so the
render id and fingerprint are stored and a moved file is followed:
resolution = the stored path if it is on disk, else the render id's / the
fingerprint's current file in `library.db`, else not found. A show copied
with "Save as" keeps the source show's absolute paths; resolution prefers the
same relative path inside *this* show when it exists. A relative path is
relative to the show (the example show in `library/shows/` ships that way).

`map:<id>` is the same idea for the show's conditioning maps
(`<show>/conditioning/<id>.png`, `wzrd.conditioning`): no pins, the file name
is the name.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from . import project

ASSETS_FILE = "assets.json"
SCHEMA = 1
PREFIX = "asset:"
MAP_PREFIX = "map:"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")

#: Well-known asset names -> what each is for (the wizard pins these).
ROLES: dict[str, str] = {
    "photo_lit": "venue photo with the projector showing full white — detection input",
    "photo_ambient": "the same view with the room lit — colour/detail source for the surface",
    "surface_lit": "rectified lit crop at the canvas — shape/ControlNet input, segmentation input",
    "surface": "dark colour-corrected surface at the canvas — nano_banana image_1, subtraction background",
    "surface_ambient": "rectified, aligned ambient photo, undarkened",
    "segmentation": "flat-colour region map — extract_color_regions input",
    "depth": "depth map of the locked crop as tuned in show setup (near = bright, 0 = sky/void; by default relative to the wall's own plane, foreground cut) — Parallax, surface_depth, a generator's depth input",
    "relief": "the wall's fine relief, 16-bit signed (32768 = flat, brighter = proud, darker = recessed) — surface_relief; for a picture use map:depth_relief",
    "depth_model": "the depth model's own map of the locked crop, untouched — show setup's depth tuning starts from it; use `depth`",
}

_lock = threading.Lock()


def check_name(name: str) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError(f"asset name {name!r}: lowercase letters, digits, _ and -, "
                         f"starting with a letter or digit, max 48 chars")
    return name


def assets_path(name: Optional[str] = None) -> Path:
    return project.project_dir(name) / ASSETS_FILE


def _read(name: Optional[str] = None) -> dict:
    try:
        data = json.loads(assets_path(name).read_text())
    except (OSError, ValueError):
        return {"schema": SCHEMA, "assets": {}}
    if not isinstance(data.get("assets"), dict):
        data["assets"] = {}
    return data


def _write(data: dict, name: Optional[str] = None) -> None:
    from wzrd.utils import write_text_atomic

    path = assets_path(name)
    write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                      path.with_name(f".{ASSETS_FILE}.tmp"))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------
def _in_this_show(stored: Path, show_dir: Path) -> Optional[Path]:
    """A path into another show (a "Save as" copy) -> the same file in this show."""
    root = project.projects_root()
    try:
        rel = stored.relative_to(root)
    except ValueError:
        return None
    if len(rel.parts) < 2 or rel.parts[0] == show_dir.name:
        return None
    local = show_dir.joinpath(*rel.parts[1:])
    return local if local.is_file() else None


def _follow(entry: dict, show_dir: Path) -> tuple[str, bool]:
    from . import library

    stored = show_dir / (entry.get("path") or "")
    if entry.get("path"):
        local = _in_this_show(stored, show_dir)
        if local:
            return str(local), True
        if stored.is_file():
            return str(stored), True
    for col, value in (("render_id", entry.get("id")), ("fp", entry.get("fp"))):
        if not value:
            continue
        rows = library.query(
            f"SELECT path, variant FROM files WHERE {col}=? AND missing=0 ORDER BY variant<>'master', last_seen DESC",
            (value,))
        hits = [r["path"] for r in rows if Path(r["path"]).is_file()]
        if hits:
            mine = [p for p in hits if Path(p).is_relative_to(show_dir)]
            return (mine or hits)[0], True
    return (str(stored) if entry.get("path") else ""), False


def _public(name: str, entry: dict, show_dir: Path) -> dict:
    path, exists = _follow(entry, show_dir)
    return {
        "name": name, "path": path, "id": entry.get("id"), "fp": entry.get("fp"),
        "kind": entry.get("kind"), "note": entry.get("note") or "",
        "pinned": entry.get("pinned"), "by": entry.get("by") or "agent", "exists": exists,
    }


def list_assets(name: Optional[str] = None) -> dict[str, dict]:
    """Every named asset of a show, resolved (see the module docstring)."""
    show_dir = project.project_dir(name)
    return {k: _public(k, v, show_dir) for k, v in sorted(_read(name)["assets"].items())}


def resolve(asset: str, name: Optional[str] = None) -> str:
    """`<name>` (or `asset:<name>`) -> the absolute path of that asset's file."""
    key = asset[len(PREFIX):] if asset.startswith(PREFIX) else asset
    show = name or project.active_project()
    entries = _read(show)["assets"]
    if key not in entries:
        known = ", ".join(sorted(entries)) or "none pinned yet"
        raise ValueError(f"show {show!r} has no asset {key!r} (its assets: {known}) — pin it in the app first (Studio ★ or Show setup)")
    path, exists = _follow(entries[key], project.project_dir(show))
    if not exists:
        raise ValueError(f"asset {key!r} of show {show!r} points at {path}, which is gone "
                         f"(not found by render id or fingerprint either) — pin it again")
    return path


def list_maps(name: Optional[str] = None) -> dict[str, dict]:
    """The show's conditioning maps on disk: id -> {path, what, index} (catalog order).
    `index` is the catalog index: the value an effect's map-picker dial (`map`) takes.
    The show's own maps (`growth_show_<n>` slots) count when its `show_maps.json`
    names them; their `what` is the show's label for them."""
    from wzrd.conditioning import CATALOG, FOLDER, MAPS, show_maps

    folder = project.project_dir(name) / FOLDER
    own = show_maps(folder)["maps"]
    out = {}
    for e in sorted(CATALOG, key=lambda e: e["index"]):
        mid = e["id"]
        if mid in MAPS:
            what = MAPS[mid][0]
        elif mid in own:
            what = f"{own[mid].get('label', mid)} (this show's own growth order; white = first)"
        else:
            continue
        if (folder / f"{mid}.png").is_file():
            out[mid] = {"path": str(folder / f"{mid}.png"), "what": what, "index": e["index"]}
    return out


def resolve_map(ref: str, name: Optional[str] = None) -> str:
    """`map:<id>` -> the absolute path of that conditioning map of the show."""
    key = ref[len(MAP_PREFIX):]
    show = name or project.active_project()
    have = list_maps(show)
    if key not in have:
        known = ", ".join(have) or "none yet (show setup makes them when it builds the pack)"
        raise ValueError(f"show {show!r} has no conditioning map {key!r} (its maps: {known})")
    return have[key]["path"]


def _is_ref(v: Any) -> bool:
    return isinstance(v, str) and v.startswith((PREFIX, MAP_PREFIX))


def expand_args(kwargs: dict[str, Any], name: Optional[str] = None) -> dict[str, Any]:
    """Swap every `asset:<name>` / `map:<id>` string — top-level, or inside a
    list — for its path."""
    def one(v: Any) -> Any:
        if not _is_ref(v):
            return v
        return resolve_map(v, name) if v.startswith(MAP_PREFIX) else resolve(v, name)

    out = {}
    for k, v in kwargs.items():
        out[k] = [one(x) for x in v] if isinstance(v, list) else one(v)
    return out


def has_refs(kwargs: dict[str, Any]) -> bool:
    return any(_is_ref(v) or (isinstance(v, list) and any(_is_ref(x) for x in v))
               for v in kwargs.values())


# ---------------------------------------------------------------------------
# Writes (the hub only)
# ---------------------------------------------------------------------------
def pin(asset: str, path: str, *, note: Optional[str] = None, by: str = "agent",
        name: Optional[str] = None) -> dict[str, dict]:
    """Point the asset *asset* at *path* (a media file; `asset:<other>` works too)."""
    from . import identity, library

    check_name(asset)
    show = name or project.active_project()
    show_dir = project.project_dir(show)
    if not show_dir.is_dir():
        raise ValueError(f"no show {show!r} (the app's Show setup creates one)")
    if path.startswith(PREFIX):
        path = resolve(path, show)
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise ValueError(f"asset paths are absolute (got {path!r})")
    p = p.resolve()
    if not p.is_file():
        raise ValueError(f"{p} is not a file")
    kind = identity.media_kind(p)
    if kind is None:
        raise ValueError(f"{p.name} is not an image or video")
    it = library.index_file(p) or {}
    with _lock:
        data = _read(show)
        prev = data["assets"].get(asset) or {}
        data["assets"][asset] = {
            "path": str(p), "id": it.get("render_id"), "fp": it.get("fp"), "kind": kind,
            "note": note if note is not None else prev.get("note", ""),
            "pinned": _now(), "by": by,
        }
        data["schema"] = SCHEMA
        _write(data, show)
    return list_assets(show)


def unpin(asset: str, *, name: Optional[str] = None) -> dict[str, dict]:
    """Forget the name (the file stays where it is)."""
    check_name(asset)
    show = name or project.active_project()
    with _lock:
        data = _read(show)
        if data["assets"].pop(asset, None) is not None:
            _write(data, show)
    return list_assets(show)


# ---------------------------------------------------------------------------
# A render re-run in another show
# ---------------------------------------------------------------------------
# A record's args hold real paths (`expand_args` runs before the record is
# written), so "More like this" on a clip made in show A, run while show B is
# open, would feed B's render A's surface, maps and growth masks. `rebase_args`
# swaps exactly those wall-bound files for B's own; anything else (a style
# image, a keyframe, another clip) is the operator's material and stays.

#: A locked crop's files (`<show>/surfaces/<run>_<suffix>`) -> the asset each is pinned as.
_CROP_ROLES = {"_lit.png": "surface_lit", "_surface.png": "surface",
               "_ambient.png": "surface_ambient", "_depth_tuned.png": "depth", "_relief.png": "relief",
               "_depth.png": "depth_model"}
#: Args that route or label a call, not what it renders: ignored when matching records.
_ROUTING_ARGS = ("dest", "out", "wait", "seed")


def _in_other_show(value: Any, show: str) -> Optional[tuple[str, tuple[str, ...]]]:
    """(other show, the path's parts inside it) for an absolute path into another show."""
    if not isinstance(value, str) or not value.startswith("/"):
        return None
    try:
        parts = Path(value).relative_to(project.projects_root()).parts
    except ValueError:
        return None
    return (parts[0], parts[1:]) if len(parts) >= 3 and parts[0] != show else None


def _growth_family(name: str) -> str:
    """`growth_mask_7.mp4` -> `growth_mask.mp4`: which of a growth_mask call's files this is."""
    p = Path(name)
    return re.sub(r"_\d+$", "", p.stem) + p.suffix


def _growth_here(path: str, show: str) -> Optional[dict]:
    """For another show's `growth_mask` output: this show's render of the same growth
    (`to`), else the call that makes it (`fix`). None when *path* is no growth mask."""
    from . import library

    row = library.query_one(
        "SELECT r.record FROM files f JOIN renders r ON r.id=f.render_id WHERE f.path=? AND r.tool='growth_mask'",
        (path,))
    if not row:
        return None
    wanted = rebase_args(library._loads(row["record"], {}).get("args") or {}, show)
    out: dict = {"what": "growth mask", "kind": "growth", "to": None}
    if wanted["missing"]:  # it grows over a map this show lacks: nothing to offer
        return {**out, "why": f"it was grown from {wanted['missing'][0]['what']}, which this show doesn't have"}
    args = {k: v for k, v in wanted["args"].items() if v is not None and k not in _ROUTING_ARGS}
    family = _growth_family(path)
    for cand in library.query(
            "SELECT f.path, r.record FROM files f JOIN renders r ON r.id=f.render_id "
            "WHERE r.tool='growth_mask' AND r.project=? AND f.missing=0 ORDER BY r.created DESC", (show,)):
        theirs = library._loads(cand["record"], {}).get("args") or {}
        same = {k: v for k, v in theirs.items() if v is not None and k not in _ROUTING_ARGS} == args
        if same and _growth_family(cand["path"]) == family and Path(cand["path"]).is_file():
            return {**out, "to": cand["path"]}
    return {**out, "fix": {"tool": "growth_mask", "args": args}}


def _counterpart(path: str, other: str, parts: tuple[str, ...], show: str) -> Optional[dict]:
    """This show's file for *path*, a wall-bound file of show *other*:
    `{what, kind, to}` (`to` None = this show has none; a growth mask may carry the
    `fix` call that makes it). None = not wall-bound, leave the arg alone."""
    from wzrd.conditioning import SHOW_SLOTS

    top, name = parts[0], parts[-1]
    if top == project.CONDITIONING and name.endswith(".png"):
        mid = Path(name).stem
        if mid in SHOW_SLOTS:  # a curated growth order of that wall: no slot here means the same
            return {"what": f"{other}'s own growth order {mid}", "kind": "map", "id": mid, "to": None}
        return {"what": f"conditioning map {mid}", "kind": "map", "id": mid,
                "to": list_maps(show).get(mid, {}).get("path")}
    role = next((k for k, v in _read(other)["assets"].items() if v.get("path") == path), None)
    if role is None and top == project.SURFACES:
        role = next((r for suffix, r in _CROP_ROLES.items() if name.endswith(suffix)), None)
    if role:
        try:
            to: Optional[str] = resolve(role, show)
        except ValueError:
            to = None
        return {"what": f"asset {role}", "kind": "asset", "id": role, "to": to}
    if top == project.PACKS and len(parts) >= 3:
        from . import provenance

        try:
            here = provenance.pack_json(show).parent.joinpath(*parts[2:])
        except Exception:  # no pack yet
            here = None
        return {"what": f"pack file {'/'.join(parts[2:])}", "kind": "pack",
                "to": str(here) if here and here.is_file() else None}
    return _growth_here(path, show)


def rebase_args(args: dict[str, Any], show: Optional[str] = None) -> dict:
    """*args* of a render made in another show, for a re-run in *show*:
    `{args, swapped, missing}`. Every arg (a str, or a str in a list) that is another
    show's surface asset, conditioning map, pack file or growth mask becomes this
    show's own (`swapped`: `{arg, what, kind, from_show, from, to}`); one this show
    has no counterpart for stays as it was and is listed in `missing` (same keys,
    no `to`; a growth mask adds `fix`, the call that renders it here)."""
    show = show or project.active_project()
    swapped: list[dict] = []
    missing: list[dict] = []

    def one(arg: str, v: Any) -> Any:
        hit = _in_other_show(v, show)
        found = _counterpart(v, hit[0], hit[1], show) if hit else None
        if not found:
            return v
        if found["to"] == v:  # a "Save as" copy still pinned to the original's file: the same wall
            return v
        entry = {"arg": arg, "from_show": hit[0], "from": v, **found}
        if found["to"]:
            swapped.append(entry)
            return found["to"]
        missing.append(entry)
        return v

    out = {k: [one(k, x) for x in v] if isinstance(v, list) else one(k, v) for k, v in args.items()}
    return {"args": out, "swapped": swapped, "missing": missing}
