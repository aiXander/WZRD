"""Deck rows are layers (show-room D4): the hub's twin of `wzrd-app/src/state/deckRows.ts`.

A row key is `layer:<layer id>` (or `_unassigned`); `decks.json` keeps each layer's selector in
`doc["layers"][id]["select"]`, so a row whose layer is in no scene any more stays, dormant, with its
clips. Filing: the first row whose layer lights exactly the target and can play a clip (a chain,
`videoClip` or a clip effect: a row's `clips` isn't False; a scene's layer, then a dormant one, and
among several, one the deck being filed into already fills), else a new dormant row `clip_<target>`, else Unassigned. Old target-keyed rows are filed by the
same rule on read. Both halves pass `deckRows.vectors.json` (`test.py mcp`); change them together.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

UNASSIGNED = "_unassigned"
LAYER_ROW = "layer:"
CANVAS = "_canvas"
GROUP_PREFIX = "group:"  # a target's group spelling; region ids can't contain ":", so the two never clash


def layer_row(layer: str) -> str:
    return LAYER_ROW + layer


def row_layer(key: str) -> Optional[str]:
    return key[len(LAYER_ROW):] if key.startswith(LAYER_ROW) else None


def exact_target(select: Any) -> Optional[str]:
    s = select if isinstance(select, dict) else {}
    if s.get("canvas") is True:
        return CANVAS
    if isinstance(s.get("region"), str):
        return s["region"]
    return GROUP_PREFIX + s["group"] if isinstance(s.get("group"), str) and s.get("merge") is True else None


def select_for(target: str) -> dict:
    if target == CANVAS:
        return {"canvas": True}
    return {"group": target[len(GROUP_PREFIX):], "merge": True} if target.startswith(GROUP_PREFIX) else {"region": target}


def free_id(base: str, taken: set[str]) -> str:
    clean = re.sub(r"^_+|_+$", "", re.sub(r"[^a-z0-9_]+", "_", base.lower())) or "layer"
    if clean not in taken:
        return clean
    i = 2
    while f"{clean}_{i}" in taken:
        i += 1
    return f"{clean}_{i}"


def file_row(target: Optional[str], rows: list[dict], targets: Optional[list[str]],
             used: Iterable[str] = ()) -> dict:
    """Where a render made for *target* is filed: {"row"} plus {"create": {layer, select}} for a new dormant row.
    *used*: the row keys the deck being filed into already fills, preferred when several scene layers (or
    several dormant rows) light the target: two layers on the full frame, the deck's earlier clips' row wins."""
    if not target or target == UNASSIGNED or (targets is not None and target not in targets):
        return {"row": UNASSIGNED}
    used = set(used)
    fits = [r for r in rows if r.get("clips") is not False and exact_target(r["select"]) == target]
    hit = next((r for d in (False, True) for mine in (True, False) for r in fits
                if r["dormant"] is d and (layer_row(r["layer"]) in used) is mine), None)
    if hit:
        return {"row": layer_row(hit["layer"])}
    layer = free_id(f"clip_{target}", {r["layer"] for r in rows})
    return {"row": layer_row(layer), "create": {"layer": layer, "select": select_for(target)}}


def known_rows(doc: dict, layers: list[dict]) -> list[dict]:
    in_scene = {b["id"] for b in layers}
    return ([{"layer": b["id"], "select": b.get("select"), "dormant": False, "clips": b.get("clips") is not False}
             for b in layers]
            + [{"layer": k, "select": (v or {}).get("select"), "dormant": True}
               for k, v in (doc.get("layers") or {}).items() if k not in in_scene])


def normalize_rows(doc: dict, layers: list[dict], targets: Optional[list[str]]) -> bool:
    """Old target-keyed rows -> layer rows, in place. True when anything moved."""
    changed = False
    for deck in doc.get("decks") or []:
        rows = deck.setdefault("rows", {})
        for key in list(rows):
            if key == UNASSIGNED or key.startswith(LAYER_ROW):
                continue
            r = file_row(key, known_rows(doc, layers), targets)
            if "create" in r:
                doc.setdefault("layers", {})[r["create"]["layer"]] = {"select": r["create"]["select"]}
            slots = rows.pop(key)
            into = rows.get(r["row"]) or []
            last = max((i for i, s in enumerate(into) if s is not None), default=-1)
            rows[r["row"]] = slots if last < 0 else into[:last + 1] + [s for s in slots if s is not None]
            changed = True
    return changed
