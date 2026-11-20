"""Bring another show's decks into a show: `counts` (what each show holds) and
`import_decks` (show setup's "Decks from", the app's `/api/project/decks`).

A deck is more than its tiles: a row is a layer (`layer:<id>`), so the layers come
too, dark, with their effects. Three things in the copy belong to the wall it was
made on, and are fitted to the new one here rather than left to fail later:

- **a layer's target**: a region or group the new pack lacks becomes the whole
  surface (the engine refuses a scene that names a missing one);
- **a map dial** holding one of the source show's own growth orders
  (`growth_show_<n>`) becomes this show's whole-wall growth, which is what the
  engine would play in its place anyway; any other map this show lacks is left
  for the tile's warning in the app;
- **the clips** stay where they are (decks reference files in place) and are
  marked `wallOk`: the operator chose to bring them, so the app doesn't flag each
  one as made for another wall.

Nothing is removed or replaced: a deck of the same name gains the tiles it doesn't
hold yet, and running it twice adds nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from fastmcp.exceptions import ToolError

from . import assets, project, provenance, shelf_tools
from .compat import normalize_scene, pack_regions

_GEN_STAGE = "gen_"  # a playing deck generator's stage (`clips.ts::GENERATOR_LAYER`)
_WHOLE = {"all": True, "merge": True}
_FRESH = {"schema": 1, "active": "Main", "decks": []}


def _read(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _slots(doc: dict) -> list[dict]:
    return [s for deck in doc.get("decks") or [] for row in (deck.get("rows") or {}).values() for s in row if s]


def counts() -> dict[str, dict]:
    """Every show that holds tiles: `{show: {decks, clips, generators}}`."""
    out = {}
    for name in project.list_projects():
        doc = _read(project.project_dir(name) / shelf_tools.DECKS_FILE)
        slots = _slots(doc) if doc else []
        if not slots:
            continue
        gens = sum(1 for s in slots if s.get("generator") is not None)
        out[name] = {"decks": len(doc["decks"]), "clips": len(slots) - gens, "generators": gens}
    return out


class _Fit:
    """The new wall, and what was changed to fit it."""

    def __init__(self, show: str):
        from wzrd.conditioning import CATALOG, SHOW_SLOTS

        pack = provenance.pack_json(show)
        manifest = json.loads(pack.read_text())
        self.regions = {r["id"] for r in pack_regions(manifest)}
        self.groups = {g["id"] for g in provenance.merged_groups(manifest, provenance._identity(pack.parent))}
        have = set(assets.list_maps(show))
        index = {e["id"]: e["index"] for e in CATALOG}
        self.wall = index.get("growth_wall") if "growth_wall" in have else None
        self.theirs = {index[s] for s in SHOW_SLOTS if s not in have}  # another wall's own orders
        self.root = project.projects_root()
        self.show = show
        self.retargeted: list[str] = []
        self.maps = 0
        self._dials: dict[str, list[str]] = {}

    def select(self, select: Any, layer: str) -> Any:
        if not isinstance(select, dict):
            return select
        gone = ("region" in select and select["region"] not in self.regions) or \
               ("group" in select and select["group"] not in self.groups)
        if gone and layer not in self.retargeted:
            self.retargeted.append(layer)
        return dict(_WHOLE) if gone else select

    def _map_dials(self, effect: Any) -> list[str]:
        if not isinstance(effect, str):
            return []
        if effect not in self._dials:
            folder = shelf_tools._effect_dir(effect)
            desc = _read(folder / "descriptor.json") if folder else None
            self._dials[effect] = [i["name"] for i in (desc or {}).get("inputs") or []
                                   if (i.get("ui") or {}).get("picks") == "map"]
        return self._dials[effect]

    def params(self, effect: Any, params: Any) -> None:
        """Map dials on another wall's own growth order -> this wall's whole-wall growth."""
        if self.wall is None or not isinstance(params, dict):
            return
        for dial in self._map_dials(effect):
            v = params.get(dial)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and round(v) in self.theirs:
                params[dial] = self.wall
                self.maps += 1

    def elsewhere(self, path: Any) -> bool:
        if not isinstance(path, str) or not path.startswith("/"):
            return False
        try:
            return Path(path).relative_to(self.root).parts[0] != self.show
        except (ValueError, IndexError):
            return False

    def slot(self, slot: dict) -> dict:
        s = json.loads(json.dumps(slot))
        s.pop("new", None)  # "an agent filed this" was said in the other show
        if s.get("generator") is not None:
            self.params(s["generator"], s.get("params"))
            image = (s.get("params") or {}).get("image")
            clip = image.get("clip") if isinstance(image, dict) else None
        else:
            clip = s.get("path")
        if self.elsewhere(clip):
            s["wallOk"] = True
        return s

    def layer(self, layer: dict) -> Optional[dict]:
        """*layer* dark on the new wall: nothing playing, its effects and dials kept.
        None for an old-shape layer that is a playing generator itself."""
        if str(layer.get("id", "")).startswith(_GEN_STAGE):
            return None
        b = json.loads(json.dumps(layer))
        b["select"] = self.select(b.get("select"), b["id"])
        stages = [st for st in b.get("stages") or [] if not str(st.get("id", "")).startswith(_GEN_STAGE)]
        if stages:
            b["stages"] = stages
        else:
            b.pop("stages", None)
        for part in [b, *stages]:
            if isinstance(part.get("params"), dict):
                part["params"].pop("image", None)  # a clip, or the generator stage just dropped
                self.params(part.get("effect"), part["params"])
        return b


def _ids(layers: list[dict]) -> set[str]:
    return {x["id"] for b in layers for x in [b, *(b.get("stages") or [])] if "id" in x}


def _merge_decks(doc: dict, src: dict, fit: _Fit) -> dict:
    added = {"decks": 0, "clips": 0, "generators": 0}
    for deck in src.get("decks") or []:
        mine = next((d for d in doc["decks"] if d.get("name") == deck.get("name")), None)
        if mine is None:
            mine = {"name": deck.get("name"), "rows": {}}
            doc["decks"].append(mine)
            added["decks"] += 1
        held = {s["path"] for row in mine["rows"].values() for s in row if s}
        for key, row in (deck.get("rows") or {}).items():
            fresh = key not in mine["rows"]
            into = mine["rows"].setdefault(key, [])
            for slot in row:
                if slot is None:
                    if fresh:
                        into.append(None)  # a new row keeps its columns
                    continue
                if slot["path"] in held:
                    continue
                held.add(slot["path"])
                into.append(fit.slot(slot))
                added["generators" if slot.get("generator") is not None else "clips"] += 1
    info = doc.setdefault("layers", {})
    for layer, record in (src.get("layers") or {}).items():
        if layer not in info:
            info[layer] = {**record, "select": fit.select(record.get("select"), layer)}
    if not any(d.get("name") == doc.get("active") for d in doc["decks"]) and doc["decks"]:
        doc["active"] = doc["decks"][0]["name"]
    return added


def _add_layers(dst_dir: Path, wanted: list[dict]) -> int:
    """The layers the scene (and its unpromoted draft) doesn't have yet, appended."""
    from wzrd.utils import write_text_atomic

    n = 0
    for path in (dst_dir / "scene.json", dst_dir / ".wzrd" / "design.scene.json"):
        raw = _read(path)
        if raw is None:
            continue
        doc = normalize_scene(raw)
        layers = doc.setdefault("layers", [])
        taken = _ids(layers)
        new = [b for b in wanted if not (_ids([b]) & taken)]
        if not new:
            continue
        layers.extend(json.loads(json.dumps(new)))
        write_text_atomic(path, json.dumps(doc, indent=2) + "\n", path.with_suffix(".tmp"))
        if path.name == "scene.json":
            n = len(new)
    return n


def import_decks(src: str, dst: str, scene: bool = True) -> dict:
    """Every deck, tile and layer of show *src* into show *dst* (see the module docstring):
    `{from, decks, clips, generators, layers, retargeted, maps, scene_layers}` — what was
    added, the layers whose target became the whole surface, how many map dials were
    moved to this wall's growth, and the fitted layers. *dst* needs its pack (Show
    setup's Regions step). `scene=False` when *dst* is open in the app: its scene has one
    writer there (`sceneCommit`), so the app adds `scene_layers` itself and `layers` is 0."""
    src, dst = project.slugify(src), project.slugify(dst)
    if src == dst:
        raise ToolError("a show can't import its own decks")
    src_dir, dst_dir = project.project_dir(src), project.project_dir(dst)
    theirs = _read(src_dir / shelf_tools.DECKS_FILE)
    if not theirs or not _slots(theirs):
        raise ToolError(f"show {src!r} has no decks to import")
    if not (dst_dir / "scene.json").is_file():
        raise ToolError(f"show {dst!r} has no pack yet: build it first (Show setup, Regions)")
    fit = _Fit(dst)
    scene = _read(src_dir / ".wzrd" / "design.scene.json") or _read(src_dir / "scene.json") or {}
    layers = [b for b in (fit.layer(x) for x in normalize_scene(scene).get("layers") or []) if b]
    added = shelf_tools._edit_json(dst_dir / shelf_tools.DECKS_FILE, _FRESH, lambda doc: _merge_decks(doc, theirs, fit))
    return {"from": src, **added, "layers": _add_layers(dst_dir, layers) if scene else 0,
            "retargeted": fit.retargeted, "maps": fit.maps, "scene_layers": layers}
